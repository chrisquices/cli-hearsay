#include "shared.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <Accelerate/Accelerate.h>
#include <sstream>
#include <unordered_map>

namespace hearsay {
namespace {
constexpr size_t width = 768;
using Embedding = std::array<float,width>;
using Tokens = vector<int>;

class WordPiece {
    std::unordered_map<string,int> vocab;
public:
    explicit WordPiece(Bytes data) {
        std::istringstream s(string(reinterpret_cast<const char*>(data.data()),data.size()));
        string piece;
        for (int id=0;std::getline(s,piece);++id) {
            if (piece.ends_with('\r')) piece.pop_back();
            vocab.emplace(piece,id);
        }
        if (vocab.at("[CLS]")!=101 || vocab.at("[SEP]")!=102 || vocab.at("[UNK]")!=100)
            throw std::runtime_error("Unexpected command tokenizer");
    }

    // Command normalization
    // already reduces the input to lower-case English words and digits.
    Tokens encode(const string& text) const {
        Tokens result{101};
        std::istringstream words(text);
        for (string word; words>>word;) {
            size_t offset=result.size();
            for (size_t start=0;start<word.size();) {
                bool found=false;
                if (word.size()<=100) for (size_t end=word.size();end>start;--end) {
                    auto it=vocab.find((start ? "##" : "")+word.substr(start,end-start));
                    if (it==vocab.end()) continue;
                    result.push_back(it->second);
                    start=end;
                    found=true;
                    break;
                }
                if (!found) { result.resize(offset); result.push_back(100); break; }
            }
        }
        result.push_back(102);
        return result;
    }
};

// BGE-base-en-v1.5. Using the existing MLX/Metal runtime keeps the weight
// matrices in their original FP16 mapping instead of expanding them on CPU.
namespace mx = mlx::core;
class Encoder {
    using Tensors = std::unordered_map<string,mx::array>;
    struct Linear {
        mx::array weight, bias;
        Linear(const Tensors& t,const string& key)
            : weight(mx::transpose(t.at(key+".weight"))), bias(t.at(key+".bias")) {}
        mx::array operator()(const mx::array& x) const { return mx::matmul(x,weight)+bias; }
    };
    struct Norm {
        mx::array weight, bias;
        Norm(const Tensors& t,const string& key)
            : weight(t.at(key+".LayerNorm.weight")), bias(t.at(key+".LayerNorm.bias")) {}
        mx::array operator()(const mx::array& x) const {
            return mx::fast::layer_norm(x,weight,bias,1e-12f);
        }
    };
    struct Layer {
        Linear query, key, value, attention, intermediate, output;
        Norm attentionNorm, outputNorm;
        Layer(const Tensors& t,const string& path)
            : query(t,path+".attention.self.query"), key(t,path+".attention.self.key"),
              value(t,path+".attention.self.value"), attention(t,path+".attention.output.dense"),
              intermediate(t,path+".intermediate.dense"), output(t,path+".output.dense"),
              attentionNorm(t,path+".attention.output"), outputNorm(t,path+".output") {}
    };
    mx::array words, positions, types;
    Norm normalizeInput;
    vector<Layer> layers;

    static Tensors load(Bytes data) {
        Tensors tensors;
        if (data.size()<16384) throw std::runtime_error("Truncated command encoder");
        auto header=reinterpret_cast<const char*>(data.data());
        auto index=Json::parse(header,header+strnlen(header,16384));
        for (const auto& [key,record]:index.items()) {
            auto offset=record[0].get<size_t>();
            auto dims=record[1].get<vector<int>>();
            mx::Shape shape;
            size_t bytes=2;
            for (int d:dims) {
                if (d<=0 || bytes>data.size()/d) throw std::runtime_error("Invalid command tensor");
                bytes*=d;
                shape.push_back(d);
            }
            if (offset%16384 || offset>data.size()-bytes) throw std::runtime_error("Invalid command weight offset");
            tensors.try_emplace(key,(void*)(data.data()+offset),shape,mx::float16,[](void*){});
        }
        return tensors;
    }
    explicit Encoder(const Tensors& t)
        : words(t.at("embeddings.word_embeddings.weight")),
          positions(t.at("embeddings.position_embeddings.weight")),
          types(t.at("embeddings.token_type_embeddings.weight")), normalizeInput(t,"embeddings") {
        layers.reserve(12);
        for (int i=0;i<12;++i) layers.emplace_back(t,"encoder.layer."+std::to_string(i));
    }
public:
    explicit Encoder(Bytes data) : Encoder(load(data)) {}
    Embedding embed(const Tokens& tokens) const {
        int n=int(tokens.size());
        auto x=mx::take(words,mx::array(tokens.data(),{n}),0);
        x=x+mx::slice(positions,{0,0},{n,768});
        x=normalizeInput(x+mx::slice(types,{0,0},{1,768}));
        for (const auto& layer:layers) {
            auto project=[&](const Linear& linear) {
                return mx::transpose(mx::reshape(linear(x),{1,n,12,64}),{0,2,1,3});
            };
            auto h=mx::fast::scaled_dot_product_attention(
                project(layer.query),project(layer.key),project(layer.value),.125f);
            h=mx::reshape(mx::transpose(h,{0,2,1,3}),{n,768});
            x=layer.attentionNorm(x+layer.attention(h));
            h=layer.intermediate(x);
            h=(h*.5f)*(1.f+mx::erf(h*.70710678118f));
            x=layer.outputNorm(x+layer.output(h));
        }
        auto cls=mx::astype(mx::slice(x,{0,0},{1,768}),mx::float32);
        auto normalized=cls/mx::sqrt(mx::sum(mx::square(cls)));
        mx::eval(normalized);
        Embedding result;
        std::copy_n(normalized.data<float>(),width,result.begin());
        if (!std::isfinite(result.front())) throw std::runtime_error("Invalid command embedding");
        return result;
    }
};

} // namespace

void Semantic::buildIndex(Bytes bge, Bytes vocab, const string& destination) {
    Encoder encoder(bge);
    WordPiece tokenizer(vocab);
    std::ofstream out(destination,std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    // App-specific bindings share phrases. Preserve the original row order
    // so runtime lookups still align with every definition.
    std::map<Tokens,Embedding> embeddings;
    for (const auto& def:definitions()) {
        if (def.phrases.empty()) throw std::runtime_error("No examples for "+def.action.id);
        for (const auto& example:def.phrases) {
            auto [row,inserted]=embeddings.try_emplace(tokenizer.encode(normalize(example)));
            if (inserted) @autoreleasepool { row->second=encoder.embed(row->first); }
            const auto& embedding=row->second;
            out.write(reinterpret_cast<const char*>(embedding.data()),sizeof(embedding));
        }
    }
}

class Semantic::Impl {
public:
    WordPiece tokenizer;
    Encoder encoder;
    std::span<const float> index;
    // Logistic regression on normalized BGE vectors. The final float is the bias.
    std::array<float,width+1> classifier;
    struct Phrase {
        std::optional<size_t> row;
        vector<size_t> bindings;
    };
    std::unordered_map<string,Phrase> catalogRows;
    struct Recent { Tokens tokens; Embedding embedding; };
    std::deque<Recent> recent;

    // Reuse only BGE vectors. App focus, arguments, and candidate ranking
    // are resolved again for every request, including repeated commands.
    std::span<const float> lookup(const string& query, const Tokens& tokens, Json& diagnostics) {
        if (auto it=catalogRows.find(query); it!=catalogRows.end() && it->second.row) {
            if (!diagnostics.is_null()) diagnostics["embedding_source"]="catalog";
            return index.subspan(*it->second.row*width,width);
        }
        for (const auto& entry:recent) {
            if (entry.tokens==tokens) {
                if (!diagnostics.is_null()) diagnostics["embedding_source"]="recent";
                return entry.embedding;
            }
        }
        if (!diagnostics.is_null()) diagnostics["embedding_source"]="inference";
        recent.push_front({tokens,encoder.embed(tokens)});
        if (recent.size()>32) recent.pop_back();
        return recent.front().embedding;
    }

    explicit Impl(const Assets& assets) : tokenizer(assets.vocab), encoder(assets.bge) {
        if (assets.classifier.size()!=sizeof(classifier))
            throw std::runtime_error("Invalid command classifier size");
        std::memcpy(classifier.data(),assets.classifier.data(),sizeof(classifier));
        if (!std::all_of(classifier.begin(),classifier.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Invalid command classifier weights");
        size_t count=0;
        const auto& defs=definitions();
        for (size_t i=0;i<defs.size();++i) {
            for (const auto& phrase:defs[i].phrases) {
                auto& entry=catalogRows[normalize(phrase)];
                if (!entry.row) entry.row=count;
                ++count;
                entry.bindings.push_back(i);
            }
            for (const auto& alias:defs[i].exactOnly)
                catalogRows[normalize(alias)].bindings.push_back(i);
        }
        if (count*sizeof(Embedding)!=assets.phrases.size() ||
            reinterpret_cast<uintptr_t>(assets.phrases.data())%alignof(float))
            throw std::runtime_error("Invalid phrase index");
        index={reinterpret_cast<const float*>(assets.phrases.data()),count*width};
        // Compile the Metal kernels on the inference queue before ready.
        auto warm=tokenizer.encode(normalize(definitions().front().phrases.front()));
        encoder.embed(warm);
    }
};

Semantic::Semantic(const Assets& assets):impl(std::make_unique<Impl>(assets)) {}
Semantic::~Semantic()=default;

void Semantic::select(Match& match,const string& query,const vector<size_t>& candidates) {
    if (candidates.empty() || query.empty()) return;
    auto& s=*impl;
    bool diagnostics=!match.diagnostics.is_null();
    // Use the whole utterance, before argument extraction replaces words with slots.
    // Candidate order gives the focused app precedence over general shortcuts.
    if (auto it=s.catalogRows.find(match.normalized);it!=s.catalogRows.end()) {
        const auto& bindings=it->second.bindings;
        for (size_t i:candidates) {
            if (std::find(bindings.begin(),bindings.end(),i)==bindings.end()) continue;
            match.action=definitions()[i].action;
            match.example=match.normalized;
            match.exact=true;
            return;
        }
        if (diagnostics) match.diagnostics["rejected"]="phrase unavailable here";
        return;
    }
    auto start=diagnostics ? now() : 0;
    auto tokens=s.tokenizer.encode(query);
    if (tokens.size()>256) {
        if (diagnostics) match.diagnostics["rejected"]="command too long";
        return;
    }
    auto embedding=s.lookup(query,tokens,match.diagnostics);
    float logit;
    vDSP_dotpr(embedding.data(),1,s.classifier.data(),1,&logit,width);
    logit+=s.classifier.back();
    if (diagnostics) {
        match.diagnostics["query"]=query;
        match.diagnostics["embedding_ms"]=(now()-start)*1000;
        match.diagnostics["command_logit"]=logit;
    }
    if (!(logit>=0)) {
        if (diagnostics) match.diagnostics["rejected"]="not a command";
        return;
    }

    // Search the entire index, including bindings unavailable in this app.
    // If a different app owns the nearest intent, don't silently substitute
    // a weaker command (e.g. "restore tab" becoming "previous tab").
    struct Candidate {
        size_t index;
        const string* phrase;
        float cosine;
    };
    const auto& defs=definitions();
    vector<Candidate> matches;
    matches.reserve(defs.size());
    auto rows=s.index;
    float nearest=-1;
    for (size_t index=0;index<defs.size();++index) {
        Candidate best{index,nullptr,-2};
        for (const auto& phrase:defs[index].phrases) {
            auto row=rows.first<width>();
            rows=rows.subspan(width);
            float score;
            vDSP_dotpr(row.data(),1,embedding.data(),1,&score,width);
            if (score>best.cosine) { best.cosine=score; best.phrase=&phrase; }
        }
        nearest=std::max(nearest,best.cosine);
        matches.push_back(best);
    }
    // Bindings are in app, family, global order. Shared names in an app
    // override a generic binding, never competing as different utterances.
    vector<Candidate> top;
    for (size_t i:candidates) {
        const auto& item=matches[i];
        if (top.size()==3 && item.cosine<=top.back().cosine) continue;
        if (std::any_of(top.begin(),top.end(),[&](const auto& other) {
            return *other.phrase==*item.phrase;
        })) continue;
        auto position=std::find_if(top.begin(),top.end(),[&](const auto& other) {
            return other.cosine<item.cosine;
        });
        top.insert(position,item);
        if (top.size()>3) top.pop_back();
    }
    const auto& best=top.front();
    const auto& action=defs[best.index].action;
    if (diagnostics) {
        const double margin=top.size()>1 ? best.cosine-top[1].cosine : best.cosine;
        auto& info=match.diagnostics;
        info["nearest"]=action.id;
        info["cosine"]=best.cosine;
        info["margin"]=margin;
        for (size_t i=0;i<top.size();++i) {
            auto& item=top[i];
            Json row{{"id",definitions()[item.index].action.id},{"phrase",*item.phrase},{"embedding",item.cosine}};
            info["candidates"].push_back(std::move(row));
        }
    }
    if (best.cosine<.82f || nearest>best.cosine+.001f) {
        if (diagnostics) match.diagnostics["rejected"]=best.cosine<.82f
            ? "weak embedding" : "nearest action unavailable here";
        return;
    }
    if (!defs[best.index].semantic) {
        if (diagnostics) match.diagnostics["rejected"]="exact phrase required";
        return;
    }
    match.action=action;
    match.example=*best.phrase;
}
} // namespace hearsay
