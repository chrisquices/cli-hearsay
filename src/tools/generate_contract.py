# This file must be byte-for-byte identical to every other CLI's src/tools/generate_contract.py.
# If any copies differ, notify the user immediately.
"""Generate the native CLI interface from contract.yaml during compilation."""

import json
from pathlib import Path
import re
import shlex
import sys

import yaml

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parents[1]
GRAMMAR = {'prefix': '--',
 'integer': '^(0|[1-9][0-9]*)$',
 'number': '^(0|[1-9][0-9]*)(\\.[0-9]+)?$',
 'boolean': {'true': True, 'false': False},
 'max-safe-integer': 9007199254740991,
 'switches': {'help': 'Show the available options.',
              'describe': 'Export the machine-readable contract.'},
 'exit-codes': {'success': 0,
                'failure': {'internal-error': 1,
                            'unknown-option': 2,
                            'invalid-options': 2,
                            'unreadable-input': 3,
                            'unsupported-input': 3,
                            'invalid-range': 3,
                            'output-conflict': 4,
                            'output-failed': 4,
                            'helper-unavailable': 5,
                            'preview-failed': 5,
                            'cancelled': 130}},
 'unknown-option': {'message': "Unknown option '{option}'. Run --help for usage."},
}
EXIT_CODES = GRAMMAR["exit-codes"]
ERRORS = EXIT_CODES["failure"]


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("!jsonata", lambda loader, node: {"!jsonata": loader.construct_scalar(node)})


def condition(entry):
    keys = [key for key in entry if key.startswith("when-")]
    if len(keys) != 1 or "options" not in entry:
        raise ValueError("Expected one when- selector and its options.")
    key = keys[0]
    return key[5:], entry[key]


def selected(entries, values):
    for entry in entries:
        if "name" in entry:
            yield entry["name"]
        else:
            key, expected = condition(entry)
            if values.get(key) == expected:
                yield from selected(entry["options"], values)


def word(value):
    return str(value).lower() if isinstance(value, bool) else str(value)


class Contract:
    def __init__(self):
        self.document = yaml.load((PROJECT / "contract.yaml").read_text(), Loader=Loader)
        if set(self.document) - {"metadata", "commands", "examples", "options"}:
            raise ValueError("Unexpected top-level contract key.")
        commands = self.document["commands"]
        self.worker = "worker" in commands
        self.mcp = "mcp" in commands
        self.fields = {}
        self.entries = self.document["options"]
        self.common = {entry["name"]: entry for entry in self.entries if "name" in entry}
        self.groups = {entry["when-operation"]: entry for entry in self.entries if "when-operation" in entry}
        if ("operation" in self.common) != bool(self.groups):
            raise ValueError("Declare --operation with its when-operation groups.")
        if not self.common:
            raise ValueError("Declare at least one required run option.")
        self.check(self.entries, {})
        self.launch = {}
        for name, command in commands.items():
            if set(command) - {"description", "command", "options"}:
                raise ValueError(f"Unexpected command property: {name}")
            if name in ("build", "run", "help", "describe"):
                if "options" in command:
                    raise ValueError(f"Unexpected options for {name}.")
                continue
            fields = command.get("options", [])
            if name in self.fields or any("name" not in field for field in fields):
                raise ValueError(f"Invalid command selector: {name}")
            self.check(fields, {})
            names = [field["name"] for field in fields]
            tokens = shlex.split(command["command"])
            start = [commands["run"]["command"]]
            if name == "mcp":
                start.append("--mcp")
            elif not fields or names[0] != name or fields[0].get("allowed-values") != [True] or fields[0]["type"] != "boolean":
                raise ValueError(f"Start {name} with its own boolean flag set to true.")
            if name == "worker" and (names != ["worker", "idle-timeout-seconds"] or fields[1]["type"] != "integer"):
                raise ValueError("Workers require --worker true and --idle-timeout-seconds.")
            if (tokens[:len(start)] != start or tokens[len(start)::2] != ["--" + key for key in names]
                    or len(tokens) != len(start) + 2 * len(names)
                    or any(not v or v.startswith("--") for v in tokens[len(start)+1::2])
                    or (name != "mcp" and tokens[2] != "true")):
                raise ValueError(f"Invalid launch command for {name}.")
            self.launch[name] = fields
        if self.worker and self.mcp and self.launch["mcp"] != self.launch["worker"][1:]:
            raise ValueError("Worker and MCP idle timeout declarations must agree.")

        # Media operations with computed bounds use the generated typed dispatch interface.
        self.typed = any("allowed-output-formats" in group or "constants" in group
                         for group in self.groups.values())
        self.branches = {}
        if self.typed:
            for name, group in self.groups.items():
                fields = self.common.copy()
                for field in group["options"]:
                    fields[field["name"]] = field
                self.branches[name] = fields
        for sample in self.document.get("examples", []):
            if set(sample) - {"title", "command", "arguments", "image", "check-session"}:
                raise ValueError("Examples must use named arguments.")
            args = sample.get("arguments", {})
            if sample["command"] == "run":
                if (list(args) != list(selected(self.entries, args))
                        or self.groups and args.get("operation") not in self.groups):
                    raise ValueError(f"Invalid option order in example: {sample['title']}")
            elif sample["command"] not in commands or args:
                raise ValueError(f"Invalid command example: {sample['title']}")

    def check(self, entries, inherited):
        shared = inherited.copy()
        seen = set()
        names = {}
        for entry in entries:
            if "name" in entry:
                name = entry["name"]
                identifier(name)
                if seen or name in shared or name in GRAMMAR["switches"] or name == "mcp":
                    raise ValueError(f"Unexpected or duplicate option: {name}")
                if entry["type"] not in TYPES or set(entry) - {
                        "name", "type", "description", "minimum", "maximum", "allowed-values", "allowed-literals"}:
                    raise ValueError(f"Expected a typed option with an explicit value: {name}")
                if TYPES[self.fields.setdefault(name, entry)["type"]] != TYPES[entry["type"]]:
                    raise ValueError(f"Inconsistent option type for --{name}.")
                shared[name] = entry
                names[name] = None
                continue
            key, value = condition(entry)
            extra = {"constants", "input-media-type", "allowed-output-formats"} if key == "operation" else set()
            if set(entry) - extra - {"when-" + key, "options"} or (key, value) in seen:
                raise ValueError(f"Unexpected property or duplicate condition: when-{key}")
            selector = shared.get(key, {})
            if (selector.get("type") == "boolean" and type(value) is bool
                    or selector.get("type") == "string" and isinstance(value, str)
                    and (key == "operation" or value in selector.get("allowed-values", []))):
                seen.add((key, value))
            else:
                raise ValueError(f"Invalid condition: when-{key} {value}")
            for name in self.check(entry["options"], shared):
                if name in names and names[name] != key:
                    raise ValueError(f"Overlapping option: {name}")
                names[name] = key
        return names



def format_example(data, sample):
    command = data["commands"][sample["command"]]["command"]
    lines = [command]
    for name, value in sample.get("arguments", {}).items():
        if not re.fullmatch("[a-z][a-z0-9-]*", name) or not isinstance(value, (str, bool, int, float)):
            raise ValueError(f"Invalid argument in {sample['title']}: {name}")
        text = word(value)
        lines.append(f"    --{name} {shlex.quote(text)}")
    return " \\\n".join(lines)


def discovery(contract, switch):
    if switch == "describe":
        return json.dumps(contract.document, ensure_ascii=False, indent=2) + "\n"
    meta = contract.document["metadata"]
    commands = contract.document["commands"]
    lines = [meta["title"], meta["description"], "", "Usage"]
    def usage(entries, indent):
        for entry in entries:
            if "name" in entry:
                continue
            key, value = condition(entry)
            suffix = params(entry["options"]) or "no additional flags"
            lines.append(f"{indent}When --{key} {word(value)}: {suffix}")
            usage(entry["options"], indent + "  ")

    def params(entries):
        return " ".join(f"--{field['name']} <{field['type']}>" for field in entries if "name" in field)

    lines.append(f"  {commands['run']['command']} {params(contract.entries)}")
    usage(contract.entries, "    ")
    for name, fields in contract.launch.items():
        prefix = " --mcp" if name == "mcp" else ""
        lines.append(f"  {commands['run']['command']}{prefix} {params(fields)}".rstrip())
    lines.extend(["", "Options"])
    for flag in GRAMMAR["switches"]:
        lines.append(f"  --{flag}  {commands[flag]['description']}")
    if contract.mcp:
        lines.append("  --mcp  " + commands["mcp"]["description"].splitlines()[0])

    def show(entries, indent):
        for entry in entries:
            if "name" in entry:
                lines.append(f"{indent}--{entry['name']} <{entry['type']}>  {entry['description']}")
            else:
                key, value = condition(entry)
                lines.append(f"{indent}When --{key} {word(value)}")
                show(entry["options"], indent + "  ")

    show(contract.entries, "  ")
    shown = set(contract.common)
    for fields in contract.launch.values():
        show([field for field in fields if field["name"] not in shown], "  ")
        shown.update(field["name"] for field in fields)
    lines.extend(["", "Examples"])
    for sample in contract.document.get("examples", []):
        if sample["command"] == "run":
            lines.extend(["", format_example(contract.document, sample)])
    for name in contract.launch:
        lines.extend(["", commands[name]["command"]])
    return "\n".join(lines) + "\n"



TYPES = {"directory-path": "std::string_view", "file-path": "std::string_view", "hex-color": "std::string_view", "string": "std::string_view", "boolean": "bool", "number": "double", "integer": "std::int64_t"}


def identifier(name):
    if not re.fullmatch("[a-z][a-z0-9]*(-[a-z0-9]+)*", name):
        raise ValueError(f"Invalid contract identifier: {name}")
    return name.replace("-", "_")


def response_header():
    ids = {name: "".join(part.capitalize() for part in name.split("-")) for name in ERRORS}
    if len(set(ids.values())) != len(ids):
        raise ValueError("Error IDs must have distinct C++ names.")
    from importlib.metadata import distribution
    license_text = distribution("nlohmann_json").read_text("licenses/LICENSE")
    yield "#pragma once"
    yield "#include <nlohmann/json.hpp>"
    yield RESPONSE
    yield "namespace cli_contract {"
    yield f"[[gnu::used]] inline constexpr char json_license[] = {json.dumps(license_text)};"
    yield "enum class ErrorId { " + ", ".join(ids.values()) + " };"
    yield f'inline int Response::success_code() {{ return {EXIT_CODES["success"]}; }}'
    yield "inline Response::Error Response::lookup(ErrorId id) {"
    yield "    switch (id) {"
    for name, member in ids.items():
        yield f'        case ErrorId::{member}: return {{"{name}", {ERRORS[name]}}};'
    yield """    }
    throw std::invalid_argument("Unregistered error ID.");
}
}"""


def json_literal(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return json.dumps(encoded, ensure_ascii=False)


def parser_header(contract, flags):
    grammar = {key: GRAMMAR[key] for key in ("prefix", "integer", "number", "boolean",
                                             "max-safe-integer", "unknown-option")}
    grammar["mcp"] = contract.mcp
    grammar["flags"] = [GRAMMAR["prefix"] + name for name in flags]
    grammar["switches"] = [GRAMMAR["prefix"] + name for name in GRAMMAR["switches"]]
    grammar["patterns"] = {"file-path": r"^(?![a-zA-Z][a-zA-Z0-9+.-]*://)(?!-$)(?:[^/\u0000]*/)*(?!\.{1,2}$)[^/\u0000]+$",
                           "hex-color": "^#[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?$"}
    yield "namespace cli_contract::detail {"
    yield f"inline constexpr char grammar_json[] = {json_literal(grammar)};"
    yield f"inline constexpr char contract_json[] = {json_literal(contract.document)};"
    yield "}"
    yield ARGUMENTS
    if not any(needs_resolver(fields) for fields in contract.branches.values()):
        return

    yield "namespace cli_contract::detail {"
    from dependencies import jsonata
    source, notice = jsonata()
    license_text = "JSONata, Copyright IBM Corp. 2016, 2017, 2018. All rights reserved.\n" + notice
    yield f"[[gnu::used]] inline constexpr char jsonata_license[] = {json.dumps(license_text)};"
    yield "inline std::string resolver_source() {"
    yield "    std::string source;"
    source += "\n;" + (TOOLS / "resolve-bounds.js").read_text()
    # Keep each UTF-8 literal below the C++17 string literal size limit.
    yield f"    source.reserve({len(source.encode('utf-8'))});"
    for index in range(0, len(source), 16000):
        yield f"    source += {json.dumps(source[index:index + 16000], ensure_ascii=False)};"
    yield "    return source;\n}\n}"
    yield RESOLVER


def argument_type(key, field):
    if "allowed-literals" in field:
        native = TYPES[field["type"]]
        return f"arg_{identifier(key)}<std::variant<{native}, std::string_view>>"
    return f'arg_{identifier(key)}<{TYPES[field["type"]]}>'


def argument_value(key, field):
    value = f'args.values.at("{key}")'
    if "allowed-literals" in field:
        native = TYPES[field["type"]]
        return f"detail::value_or_literal<{native}>({value})"
    if TYPES[field["type"]] == "std::string_view":
        return f"{value}.get_ref<const std::string&>()"
    return f'{value}.get<{TYPES[field["type"]]}>()'


def needs_resolver(fields):
    return any(isinstance(v, dict) and "!jsonata" in v for field in fields.values() for v in field.values())


def dispatch(commands):
    for name, fields in commands.items():
        yield f'        if (args.values.at("operation") == "{name}") {{'
        if needs_resolver(fields):
            yield "            args.resolve_bounds();"
        yield "            args.validate();"
        yield f"            return run_{identifier(name)}("
        args = [f"{argument_type(key, field)}{{{argument_value(key, field)}}}" for key, field in fields.items()]
        yield "                " + ",\n                ".join(args) + ");"
        yield "        }"
    yield '        throw detail::OptionError("Invalid value for --operation.");'


def header(contract):
    if contract.typed:
        yield from response_header()
    else:
        yield "#pragma once"
        yield "#include <nlohmann/json.hpp>"
        yield "#include <cstdio>"
        yield "#include <cmath>"
        yield "namespace cli_contract { enum class ErrorId { UnknownOption, InvalidOptions }; }"
    commands = contract.branches
    flags = sorted(contract.fields)
    yield from parser_header(contract, flags)
    if contract.worker or contract.mcp:
        yield TASK_OPTIONS
    if contract.worker:
        yield WORKER
    yield "namespace cli_contract {"
    for switch in GRAMMAR["switches"]:
        value = discovery(contract, switch)
        yield f"inline constexpr std::string_view {identifier(switch)} ="
        for line in value.splitlines(keepends=True):
            yield "    " + json.dumps(line, ensure_ascii=False)
        yield ";"

    if not contract.typed:
        yield "struct Input {"
        yield "    const detail::Json& values;"
        if contract.mcp:
            yield '    bool mcp() const { return values.contains("mcp"); }'
        for key, field in contract.fields.items():
            method = identifier(key)
            kind = TYPES[field["type"]].replace("std::string_view", "std::string")
            yield f'    {kind} {method}() const {{ return values.at("{key}").get<{kind}>(); }}'
            if key not in contract.common:
                yield f'    bool has_{method}() const {{ return values.contains("{key}"); }}'
        yield "};"
        yield ENTRY_BEGIN
        if contract.worker:
            yield """        return worker::serve(args, [&](detail::Arguments& task) {
            task.validate();
            return handler(Input{task.values});
        });"""
        else:
            yield """        args.validate();
        return handler(Input{args.values});"""
        yield ENTRY_END
        return

    # A name change must break the signature even when both values have the same scalar type.
    for flag in flags:
        yield f"template<class T> struct arg_{identifier(flag)} {{ T value; }};"

    for branch, group in contract.groups.items():
        if "constants" in group:
            yield f"struct constants_{identifier(branch)} {{"
            for key, value in group["constants"].items():
                if type(value) is not int or abs(value) > GRAMMAR["max-safe-integer"]:
                    raise ValueError(f"Expected a safe integer for {branch}.{key}")
                yield f"    static constexpr std::int64_t {identifier(key)} = {value};"
            yield "};"

    yield "\nstruct Commands {\n    virtual ~Commands() = default;"
    if contract.mcp:
        yield "    virtual int run_mcp(const detail::Json& launch) = 0;"
    for name, fields in commands.items():
        arguments = [argument_type(key, field) for key, field in fields.items()]
        yield f"    virtual Response run_{identifier(name)}(\n        " + ",\n        ".join(arguments) + ") = 0;"

    yield """
    int run(int argc, const char* const* argv) {
        if (started.test_and_set()) return Response::lookup(ErrorId::InternalError).code;
        const int write_error = Response::lookup(ErrorId::OutputFailed).code;
        if (argc == 2) {
            const std::string_view flag(argv[1]);"""
    for switch in GRAMMAR["switches"]:
        flag = json.dumps(GRAMMAR["prefix"] + switch)
        yield f"            if (flag == {flag}) return Response::write({identifier(switch)}, Response::success_code(), write_error);"
    yield """        }
        auto write = [&](const Response& response) {
            return Response::write(response.line_, response.code_, write_error);
        };
        try {
            detail::Arguments args(argc, argv);"""
    if contract.mcp:
        yield """            if (args.values.contains("mcp")) {
                args.validate();
                return run_mcp(args.values);
            }"""
    if contract.worker:
        yield """            return worker::serve(args, [&](detail::Arguments& task) {
                const auto response = dispatch(task);
                if (!worker::active()) return write(response);
                worker::output(nlohmann::json::parse(response.line_));
                return response.code_;
            });"""
    else:
        yield "            return write(dispatch(args));"
    yield """        } catch (const detail::OptionError& error) {
            return write(Response::failure(error.id, error.what()));
        } catch (...) {
            return write(Response::failure(ErrorId::InternalError, "The command could not produce a valid response."));
        }
    }

private:
    inline static std::atomic_flag started = ATOMIC_FLAG_INIT;

    Response dispatch(detail::Arguments& args) {"""
    yield from dispatch(commands)
    yield """    }
};

inline int run(int argc, const char* const* argv, Commands&& commands) {
    return commands.run(argc, argv);
}
}"""


# C++17 runtime embedded in the generated header. The executable is self-contained.
RESPONSE = r"""#include <atomic>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cli_contract {

enum class ErrorId;
struct Commands;

class [[nodiscard]] Response final {
public:
    static Response success(nlohmann::json::object_t result) {
        return Response(std::move(result), nullptr, success_code());
    }

    static Response empty() {
        return Response(nullptr, nullptr, success_code());
    }

    static Response failure(ErrorId id, std::string_view message) {
        if (message.find_first_not_of(" \r\n\t") == std::string_view::npos) {
            throw std::invalid_argument("An error message is required.");
        }
        const auto error = lookup(id);
        return Response(nullptr, {{"id", error.name}, {"message", message}}, error.code);
    }

private:
    friend struct Commands;
    struct Error { const char* name; int code; };

    // Generated from the embedded error registry.
    static Error lookup(ErrorId);
    static int success_code();

    const std::string line_;
    const int code_;

    static void validate(const nlohmann::json& value) {
        if (value.is_discarded() || value.is_binary()
                || (value.is_number_float() && !std::isfinite(value.get<double>()))) {
            throw std::invalid_argument("The result contains a non-JSON value.");
        }
        if (value.is_structured()) {
            for (const auto& item : value) validate(item);
        }
    }

    static std::string serialize(const nlohmann::json& result, const nlohmann::json& error) {
        validate(result);
        return nlohmann::ordered_json{{"result", result}, {"error", error}}.dump() + '\n';
    }

    Response(const nlohmann::json& result, const nlohmann::json& error, int code)
        : line_(serialize(result, error)), code_(code) {}

    static int write(std::string_view bytes, int code, int write_error) {
        if (std::fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size() || std::fflush(stdout)) {
            return write_error;
        }
        return code;
    }
};

}"""


ARGUMENTS = r"""#include <algorithm>
#include <cstdint>
#include <regex>
#include <variant>

namespace cli_contract::detail {

using Json = nlohmann::ordered_json;

struct OptionError : std::runtime_error {
    ErrorId id;

    explicit OptionError(const std::string& message, ErrorId code = ErrorId::InvalidOptions)
        : std::runtime_error(message), id(code) {}
};

inline const std::string& text(const Json& value) {
    return value.get_ref<const std::string&>();
}

inline bool contains(const Json& list, const Json& value) {
    return std::find(list.begin(), list.end(), value) != list.end();
}

template<class T>
std::variant<T, std::string_view> value_or_literal(const Json& value) {
    if (value.is_string()) return std::string_view(text(value));
    return value.get<T>();
}

// The shortest decimal for the parsed value must represent the original input.
inline bool exact_decimal(std::string_view token, double value) {
    if (token.find('.') != token.npos) {
        while (token.back() == '0') token.remove_suffix(1);
        if (token.back() == '.') token.remove_suffix(1);
    }
    if (std::trunc(value) == value) return token == std::to_string(static_cast<std::int64_t>(value));

    // Floating-point std::to_chars requires macOS 13.3. Use the bundled JSON
    // writer and expand its scientific notation to the CLI's decimal syntax.
    auto decimal = Json(value).dump();
    const auto exponent = decimal.find('e');
    if (exponent != decimal.npos) {
        const int point = 1 + std::stoi(decimal.substr(exponent + 1));
        decimal.resize(exponent);
        if (decimal.size() > 1) decimal.erase(1, 1);
        if (point <= 0) decimal = "0." + std::string(-point, '0') + decimal;
        else decimal.insert(point, 1, '.');
    }
    return token == decimal;
}

// All shared fields and every matching group are consumed in declaration order.
// The same traversal drives CLI parsing, worker/MCP requests and Supervisor.
struct Selection {
    std::vector<const Json*> fields;
    const Json* operation = nullptr;

    Selection(const Json& doc, const Json& values) {
        const Json* launch = nullptr;
        for (const auto& pair : doc.at("commands").items()) {
            if (!values.contains(pair.key())) continue;
            if (pair.key() != "mcp" && !pair.value().contains("options")) continue;
            if (launch) throw OptionError("Choose exactly one command.");
            launch = &pair.value();
        }
        if (launch) {
            if (launch->contains("options")) append(launch->at("options"), values);
            return;
        }
        append(doc.at("options"), values);
        if (values.contains("operation") && !operation) throw OptionError("Invalid value for --operation.");
    }

private:
    void append(const Json& entries, const Json& values) {
        for (const auto& entry : entries) {
            if (entry.contains("name")) {
                fields.push_back(&entry);
                continue;
            }
            for (const auto& pair : entry.items()) {
                if (pair.key().compare(0, 5, "when-") != 0) continue;
                const auto key = pair.key().substr(5);
                if (!values.contains(key)) continue;
                const auto& actual = values.at(key);
                const auto& expected = pair.value();
                if (actual == expected || (expected.is_boolean() && actual == expected.dump())) {
                    if (key == "operation") operation = &entry;
                    append(entry.at("options"), values);
                }
                break;
            }
        }
    }
};

// JSON object order is immaterial. Reconstruct argv in the contract's order.
inline std::vector<std::string> task_arguments(const Json& doc, const Json& options) {
    if (!options.is_object() || options.contains("stdin") || options.contains("worker") ||
        options.contains("idle-timeout-seconds") || options.contains("mcp"))
        throw OptionError("Supply one task using named options.");
    const Selection selected(doc, options);
    std::vector<std::string> args;
    for (const auto* field : selected.fields) {
        const auto& name = text(field->at("name"));
        if (!options.contains(name)) throw OptionError("Missing required option --" + name + ".");
        const auto& value = options.at(name);
        const auto& type = text(field->at("type"));
        const bool literal = field->contains("allowed-literals") && contains(field->at("allowed-literals"), value);
        if (!literal && !(type == "boolean" ? value.is_boolean() :
                          type == "integer" ? value.is_number_integer() :
                          type == "number" ? value.is_number() : value.is_string()))
            throw OptionError("Invalid JSON type for --" + name + ".");
        if (!literal && field->contains("allowed-values") && !contains(field->at("allowed-values"), value))
            throw OptionError("Invalid value for --" + name + ".");
        auto token = value.is_string() ? text(value) : value.dump();
        if (token.empty() || token.find('\0') != std::string::npos || token.compare(0, 2, "--") == 0)
            throw OptionError("Expected a value for --" + name + ".");
        args.push_back("--" + name);
        args.push_back(std::move(token));
    }
    if (selected.fields.size() != options.size()) throw OptionError("Unknown or inactive task option.");
    return args;
}


class Arguments {
    const Json rules = Json::parse(grammar_json);
    const std::string& prefix = text(rules.at("prefix"));

    Json decode(const std::string& flag, const std::string& token, const Json& option) const {
        const auto& kind = text(option.at("type"));
        const auto literals = option.find("allowed-literals");
        if (literals != option.end() && contains(*literals, token)) return token;
        const auto& patterns = rules.at("patterns");
        if (kind == "string" || kind == "directory-path") {
            if (token.empty()) throw OptionError(flag + " requires a nonempty value.");
            return token;
        }
        if (patterns.contains(kind)) {
            if (std::regex_match(token, std::regex(text(patterns.at(kind))))) return token;
        } else if (kind == "boolean") {
            const auto& words = rules.at(kind);
            if (words.contains(token)) return words.at(token);
        } else if (std::regex_match(token, std::regex(text(rules.at(kind))))) {
            const auto parsed = Json::parse(token, nullptr, false);
            if (!parsed.is_number() || parsed > rules.at("max-safe-integer")) {
                throw OptionError(flag + " exceeds the safe numeric range.");
            }
            if (kind == "integer" && parsed.is_number_integer()) return parsed.get<std::int64_t>();
            const auto number = parsed.get<double>();
            if (kind == "number" && std::isfinite(number) && exact_decimal(token, number)) return number;
        }
        std::string alternatives;
        if (literals != option.end()) {
            alternatives = literals->size() == 1 ? " or " + literals->front().dump() : " or one of " + literals->dump();
        }
        throw OptionError(flag + " requires a valid " + kind + " value" + alternatives + ".");
    }

    void check(const Json& option) const {
        const auto& name = text(option.at("name"));
        const auto& value = values.at(name);
        if (option.contains("allowed-literals") && contains(option.at("allowed-literals"), value)) return;
        for (const std::string key : {"minimum", "maximum"}) {
            if (!option.contains(key)) continue;
            const auto& limit = option.at(key);
            if (!limit.is_number()) throw OptionError("Invalid " + key + " for " + prefix + name + ".");
            if (value.is_number() && (key == "minimum" ? value < limit : value > limit)) {
                throw OptionError(prefix + name + " " + key + " is " + limit.dump() + ".");
            }
        }
        if (option.contains("allowed-values")) {
            const auto& allowed = option.at("allowed-values");
            if (!allowed.is_array() || !contains(allowed, value)) {
                throw OptionError(prefix + name + " must be one of " + allowed.dump() + ".");
            }
        }
    }

    void check_output(const Json& formats) const {
        const auto& path = text(values.at("output"));
        const auto dot = path.rfind('.');
        if (formats.is_array() && dot != path.npos && dot != 0 && path[dot - 1] != '/') {
            auto suffix = path.substr(dot + 1);
            for (auto& ch : suffix) {
                if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
            }
            if (contains(formats, suffix)) return;
        }
        throw OptionError(prefix + "output requires a file extension from " + formats.dump() + ".");
    }

public:
    Json document = Json::parse(contract_json);
    Json values = Json::object();

    Arguments(int argc, const char* const* argv) {
        Json names = Json::array();
        const bool mcp = rules.at("mcp") == true && argc > 1 && std::string_view(argv[1]) == "--mcp";
        if (mcp) values["mcp"] = true;
        for (int i = mcp ? 2 : 1; i < argc; i += 2) {
            const std::string flag(argv[i]);
            try {
                (void)Json(flag).dump();
                if (i + 1 < argc) (void)Json(argv[i + 1]).dump();
            } catch (const Json::type_error&) {
                throw OptionError("Arguments must be valid UTF-8.");
            }
            if (flag == prefix || flag.rfind(prefix, 0) != 0)
                throw OptionError("Expected a named option. Run --help for usage.");
            if (flag == "--mcp" && rules.at("mcp") == true)
                throw OptionError("Use --mcp once as the first option.");
            if (contains(rules.at("switches"), flag)) throw OptionError("Use " + flag + " alone.");
            if (!contains(rules.at("flags"), flag)) {
                auto message = text(rules.at("unknown-option").at("message"));
                message.replace(message.find("{option}"), sizeof("{option}") - 1, flag);
                throw OptionError(message, ErrorId::UnknownOption);
            }
            const auto name = flag.substr(prefix.size());
            if (values.contains(name)) throw OptionError("Repeated option " + flag + ".");
            if (i + 1 >= argc || !*argv[i + 1] || std::string_view(argv[i + 1]).rfind(prefix, 0) == 0)
                throw OptionError("Missing separate value for " + flag + ".");
            names.push_back(name);
            values[name] = argv[i + 1];
        }

        const Selection selected(document, values);
        Json expected = Json::array();
        std::string missing;
        for (const auto* field : selected.fields) {
            const auto& name = text(field->at("name"));
            if (!values.contains(name)) missing += " " + prefix + name;
            expected.push_back(name);
        }
        if (!missing.empty()) throw OptionError("Missing required options:" + missing + ".");
        if (names != expected) {
            if (mcp && expected.empty()) throw OptionError("Use --mcp alone.");
            std::string order = "Required order:";
            if (mcp) order += " --mcp";
            for (const auto& name : expected) order += " " + prefix + text(name);
            throw OptionError(order);
        }
        for (const auto* field : selected.fields) {
            const auto& name = text(field->at("name"));
            values[name] = decode(prefix + name, text(values.at(name)), *field);
        }
    }

    void resolve_bounds();

    void validate() const {
        const Selection selected(document, values);
        for (const auto* field : selected.fields) check(*field);
        if (selected.operation && selected.operation->contains("allowed-output-formats"))
            check_output(selected.operation->at("allowed-output-formats"));
    }

};

}"""


RESOLVER = r"""#include <JavaScriptCore/JavaScript.h>
#include <memory>

namespace cli_contract::detail {

inline Json evaluate(const Json& payload) {
    using Context = std::unique_ptr<OpaqueJSContext, decltype(&JSGlobalContextRelease)>;
    using String = std::unique_ptr<OpaqueJSString, decltype(&JSStringRelease)>;
    const Context context(JSGlobalContextCreate(nullptr), JSGlobalContextRelease);
    if (!context) throw std::runtime_error("Cannot create a JSONata context.");

    const auto script = [&](const char* source) {
        const String code(JSStringCreateWithUTF8CString(source), JSStringRelease);
        auto value = JSEvaluateScript(context.get(), code.get(), nullptr, nullptr, 1, nullptr);
        if (!value) throw std::runtime_error("Cannot evaluate the embedded JSONata resolver.");
        return value;
    };
    // Only the bundled resolver is executable. Both expressions and argv are JSON data.
    const String data(JSStringCreateWithUTF8CString(payload.dump().c_str()), JSStringRelease);
    const auto input = JSValueMakeFromJSONString(context.get(), data.get());
    const auto function = JSValueToObject(context.get(), script(resolver_source().c_str()), nullptr);
    if (!input || !function || !JSObjectCallAsFunction(context.get(), function, nullptr, 1, &input, nullptr)) {
        throw std::runtime_error("Cannot run the JSONata resolver.");
    }
    const String reply(JSValueToStringCopy(context.get(), script("response"), nullptr), JSStringRelease);
    if (!reply) throw std::runtime_error("Missing JSONata response.");
    std::string buffer(JSStringGetMaximumUTF8CStringSize(reply.get()), '\0');
    const auto length = JSStringGetUTF8CString(reply.get(), buffer.data(), buffer.size());
    if (!length) throw std::runtime_error("Invalid JSONata response.");
    buffer.resize(length - 1);
    auto response = Json::parse(buffer);
    if (response.contains("error")) throw OptionError(text(response.at("error")));
    return std::move(response.at("results"));
}

inline void Arguments::resolve_bounds() {
    auto options = evaluate(Json{{"document", document}, {"values", values}});
    for (auto& entry : document.at("options")) {
        if (entry.contains("when-operation") && entry.at("when-operation") == values.at("operation")) {
            entry.at("options") = std::move(options);
            return;
        }
    }
    throw OptionError("Invalid value for --operation.");
}

}"""

TASK_OPTIONS = r"""namespace cli_contract::detail {
// Use the contract's flag order even if a JSON encoder sorts its keys.
inline std::vector<std::string> task_words(const nlohmann::json& options) {
    static const Json doc = Json::parse(contract_json);
    auto words = task_arguments(doc, options);
    words.insert(words.begin(), "worker");
    return words;
}
}
"""

WORKER = r"""#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <poll.h>
#include <set>
#include <unistd.h>

namespace cli_contract::worker {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using detail::OptionError;

// A worker executes exactly one request at a time. Only its event writer owns framing.
inline std::string task_id;
inline int last_percent = -1;
inline bool active() { return !task_id.empty(); }

struct BrokenPipe {};
inline void send(Json result, Json error = nullptr) {
    auto body = Json{{"result", std::move(result)}, {"error", std::move(error)}};
    const auto line = body.dump(-1, ' ', false, Json::error_handler_t::replace) + '\n';
    if (std::fwrite(line.data(), 1, line.size(), stdout) != line.size() || std::fflush(stdout))
        throw BrokenPipe{};
}

inline void event(const char* name, Json fields = Json::object()) {
    fields["event"] = name;
    if (active()) fields["task_id"] = task_id;
    send(std::move(fields));
}

inline void progress(int percent) {
    if (!active() || percent <= last_percent) return;
    last_percent = percent;
    event("progress", {{"percent", percent}});
}

inline void error(Json value) {
    value["event"] = "error";
    if (active()) value["task_id"] = task_id;
    send(nullptr, std::move(value));
}

inline void output(const Json& body) {
    if (!body.at("error").is_null()) error(body.at("error"));
    else event("output", {{"data", body.at("result")}});
}

inline Json request_options(const std::string& line) {
    std::set<std::string> keys[2];
    Json input = Json::parse(line, [&](int depth, Json::parse_event_t type, Json& token) {
        if (depth > 2 || type == Json::parse_event_t::array_start ||
            (type == Json::parse_event_t::key && (depth < 1 || !keys[depth - 1].insert(token.get<std::string>()).second)))
            throw OptionError("Expected one request with unique, scalar options.");
        return true;
    }, false);
    if (!input.is_object() || !input.contains("id") || !input.at("id").is_string())
        throw OptionError("Expected one JSON object with a string id and an options object.");
    const auto& id = input.at("id").get_ref<const std::string&>();
    if (id.empty() || id.size() > 512 || id.find('\0') != id.npos)
        throw OptionError("The task id must contain 1 to 512 bytes.");
    task_id = id;
    if (input.size() != 2 || !input.contains("options") || !input.at("options").is_object())
        throw OptionError("Supply only id and options.");
    return std::move(input.at("options"));
}

template<class Run>
int with_options(const Json& options, Run&& run) {
    const auto words = detail::task_words(options);
    std::vector<const char*> pointers;
    for (const auto& word : words) pointers.push_back(word.c_str());
    detail::Arguments args(static_cast<int>(pointers.size()), pointers.data());
    if (Json(args.values) != options) throw OptionError("Use the JSON types declared by the contract.");
    progress(0);
#ifdef __OBJC__
    @autoreleasepool { return run(args); }
#else
    return run(args);
#endif
}

template<class Run>
int serve(detail::Arguments& launch, Run run) {
    if (!launch.values.contains("worker")) return run(launch);
    launch.validate();
    const auto idle = std::chrono::seconds(launch.values.at("idle-timeout-seconds").get<int>());
    std::signal(SIGPIPE, SIG_IGN);
    try {
        event("ready");
        auto deadline = Clock::now() + std::chrono::seconds(10);
        std::string line;
        bool oversized = false;
        for (;;) {
            const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (remaining <= 0) return 0;
            pollfd input{STDIN_FILENO, POLLIN, 0};
            const int ready = poll(&input, 1, static_cast<int>(std::min<int64_t>(INT_MAX, remaining)));
            if (!ready || (ready < 0 && errno == EINTR)) continue;
            if (ready < 0 || input.revents & (POLLERR | POLLNVAL)) return 1;
            char bytes[8192];
            const auto size = read(STDIN_FILENO, bytes, sizeof bytes);
            if (size < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (size < 0) return 1;
            if (!size && line.empty() && !oversized) return 0;
            for (ssize_t i = 0; i < (size ? size : 1); ++i) {
                if (size && bytes[i] != '\n') {
                    if (line.size() >= 65536) oversized = true;
                    else line.push_back(bytes[i]);
                    continue;
                }
                int code = 2;
                last_percent = -1;
                try {
                    if (oversized) throw OptionError("Worker request exceeds 64 KiB.");
                    code = with_options(request_options(line), run);
                } catch (const OptionError& ex) {
                    error({{"id", "invalid-options"}, {"message", ex.what()}});
                } catch (const std::invalid_argument& ex) {
                    error({{"id", "invalid-input"}, {"message", ex.what()}});
                } catch (const std::exception& ex) {
                    error({{"id", "runtime-error"}, {"message", ex.what()}});
                    code = 1;
                }
                if (!code) progress(100);
                event("completed", {{"exit_code", code}});
                task_id.clear();
                line.clear();
                oversized = false;
                if (code == 130) return 130;
                if (!size || idle.count() == 0) return 0;
                deadline = Clock::now() + idle;
            }
        }
    } catch (const BrokenPipe&) { return 1; }
}
}"""

ENTRY_BEGIN = r"""
template<class Handler>
int run(int argc, const char* const* argv, Handler handler) {
    const auto write = [](std::string_view bytes, int status) {
        return std::fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size() && !std::fflush(stdout) ? status : 1;
    };
    if (argc == 2 && std::string_view(argv[1]) == "--help") return write(help, 0);
    if (argc == 2 && std::string_view(argv[1]) == "--describe") return write(describe, 0);
    try {
        detail::Arguments args(argc, argv);"""
ENTRY_END = r"""    } catch (const detail::OptionError& e) {
        const auto id = e.id == ErrorId::UnknownOption ? "unknown-option" : "invalid-options";
        detail::Json error = {{"id", id}, {"message", e.what()}};
        return write(detail::Json{{"result", nullptr}, {"error", error}}.dump() + "\n", 2);
    }
}
}
"""


def generate(directory):
    (directory / "contract.hpp").write_text("\n".join(header(Contract())) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
