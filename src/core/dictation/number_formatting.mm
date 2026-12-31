#include "shared.hpp"
#include <text-normalizer.h>
#include <cctype>
#include <sstream>
#include <unordered_set>

namespace hearsay {
// English NeMo TOKENIZE_AND_CLASSIFY and ALL graphs from
// huggingface.co/mayjain00010101/inversetextnormalization_en_us.
class NumberFormatter::Impl {
    static kaldifst::TextNormalizer graph(Bytes bytes) {
        std::istringstream input(string(reinterpret_cast<const char*>(bytes.data()),bytes.size()));
        return kaldifst::TextNormalizer(input);
    }
    kaldifst::TextNormalizer tagger,verbalizer;

    string render(string token) const {
        if (token.starts_with("name: \"") && token.ends_with('"'))
            return token.substr(7,token.size()-8);
        // NeMo emits currency after the amount. Its verbalizer expects currency first.
        if (token.starts_with("money { ")) {
            auto start=token.find("currency: \"");
            if (start==string::npos) return {};
            auto end=token.find('"',start+11);
            if (end==string::npos) return {};
            auto currency=token.substr(start,end-start+1);
            token.erase(start,currency.size()+1);
            token.insert(8,currency+" ");
        }
        auto value=verbalizer.Normalize(token);
        if (value.empty()) return {};
        if (token.starts_with("time { ")) {
            if (value.front()=='0' && value.size()>2 && value[2]==':') value.erase(0,1);
            if (value.ends_with(" p.m.")) value.replace(value.size()-4,4,"PM");
            if (value.ends_with(" a.m.")) value.replace(value.size()-4,4,"AM");
        } else if (token.starts_with("date { ")) {
            value.front()=std::toupper(static_cast<unsigned char>(value.front()));
            if (token.find("day:")!=string::npos && token.find("year:")==string::npos) {
                auto pos=value.find_last_of(' ');
                if (pos!=string::npos && pos+1<value.size() && value.size()-pos<=3 &&
                    value.find_first_not_of("0123456789",pos+1)==string::npos) {
                    int day=std::stoi(value.substr(pos+1));
                    static constexpr const char *suffix[]={"th","st","nd","rd"};
                    value+=suffix[day/10!=1 && day%10<=3 ? day%10 : 0];
                }
            }
        } else if (value.ends_with(" %")) value.erase(value.size()-2,1);
        return value;
    }
public:
    explicit Impl(const Assets& assets):tagger(graph(assets.itnTagger)),verbalizer(graph(assets.itnVerbalizer)) {}

    string normalize(const string& text) const {
        auto tagged=tagger.Normalize(text);
        constexpr std::string_view prefix="tokens { ",boundary=" } tokens { ";
        string result;
        for (size_t i=0;i<tagged.size();) {
            if (tagged.compare(i,prefix.size(),prefix)!=0) return text;
            i+=prefix.size();
            auto end=tagged.find(boundary,i);
            if (end==string::npos) {
                if (!tagged.ends_with(" }")) return text;
                end=tagged.size()-2;
            }
            auto part=render(tagged.substr(i,end-i));
            if (part.empty()) return text;
            if (!result.empty()) result+=' ';
            result+=part;
            i=end+3;
        }
        return result.empty()?text:result;
    }
};

NumberFormatter::NumberFormatter(const Assets& assets):impl(std::make_unique<Impl>(assets)) {}
NumberFormatter::~NumberFormatter()=default;
string NumberFormatter::normalize(const string& text) const { return impl->normalize(text); }

bool NumberFormatter::startsNumber(const string& word) {
    static const std::unordered_set<string> starters{
        "zero","one","two","three","four","five","six","seven","eight","nine","ten",
        "eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen",
        "twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety","hundred","thousand",
        "million","billion","trillion","minus","negative","point","first","second","third","fourth",
        "fifth","sixth","seventh","eighth","ninth","tenth","january","february","march","april",
        "may","june","july","august","september","october","november","december"
    };
    string key;
    for (unsigned char c:word) if (std::isalpha(c)) key+=std::tolower(c);
    return starters.contains(key);
}
}
