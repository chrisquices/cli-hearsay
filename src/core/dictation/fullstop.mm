#include "microphone/networks.hpp"
#include <mlx/mlx.h>
#include <mlx/io.h>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <unordered_map>

namespace hearsay {
namespace mx=mlx::core;
using mx::array;

class FullStop::Impl {
    UnigramTokenizer tokenizer;
    std::unordered_map<string,array> weights;

    array embedding(const string& key,const array& ids) const {
        auto rows=[&](const string& suffix) { return mx::take(weights.at(key+suffix),ids,0); };
        return mx::dequantize(rows(".weight"),rows(".scales"),rows(".biases"),64,8);
    }

    array linear(const array& x,const string& key) const {
        auto& w=weights.at(key+".weight");
        auto scales=weights.find(key+".scales");
        auto y=scales==weights.end() ? mx::matmul(x,mx::transpose(w))
            : mx::quantized_matmul(x,w,scales->second,weights.at(key+".biases"),true,64,8);
        return y+weights.at(key+".bias");
    }

    array norm(const array& x,const string& key) const {
        return mx::fast::layer_norm(x,weights.at(key+".weight"),weights.at(key+".bias"),1e-12f);
    }

    std::pair<array,array> predict(const vector<int>& ids) const {
        int n=int(ids.size());
        auto x=embedding("embeddings.word",array(ids.data(),{n}))
              +embedding("embeddings.position",mx::arange(n))
              +embedding("embeddings.token_type",mx::zeros({1},mx::int32));
        x=norm(x,"embeddings.norm");
        for (int i=0;i<6;++i) {
            string key="layers."+std::to_string(i)+".";
            auto heads=[&](const string& name) {
                return mx::transpose(mx::reshape(linear(x,key+name),{1,n,8,64}),{0,2,1,3});
            };
            auto h=mx::fast::scaled_dot_product_attention(heads("query"),heads("key"),heads("value"),.125f);
            h=mx::reshape(mx::transpose(h,{0,2,1,3}),{n,512});
            x=norm(x+linear(h,key+"attention_output"),key+"attention_norm");
            h=linear(x,key+"intermediate");
            h=(h*.5f)*(1.f+mx::erf(h*.70710678118f));
            x=norm(x+linear(h,key+"output"),key+"output_norm");
        }
        auto head=[&](const array& input,const string& key) {
            auto h=linear(input,key+".0");
            return linear(mx::maximum(h,mx::zeros_like(h)),key+".1");
        };
        auto post=mx::argmax(head(x,"decoder.post"),-1);
        auto punct=mx::take(weights.at("decoder.punctuation_embedding.weight"),post,0);
        auto boundary=mx::argmax(head(mx::concatenate({x,punct},1),"decoder.seg"),-1);
        auto shifted=mx::concatenate({mx::zeros({1},boundary.dtype()),mx::slice(boundary,{0},{n-1})},0);
        auto previous=mx::reshape(mx::astype(shifted,x.dtype()),{n,1});
        auto caps=head(mx::concatenate({x,previous},1),"decoder.cap")>0;
        mx::eval(post,caps);
        return {post,caps};
    }

public:
    explicit Impl(const Assets& assets) : tokenizer(assets.fullstopVocab,4) {
        Networks files;
        weights=mx::load_safetensors(files.write("fullstop.safetensors",assets.fullstop)).first;
    }

    string format(const string& text) const {
        if (text.empty() || text.find_first_of("\r\n")!=string::npos) return text;
        string input=" "+text;
        auto pieces=tokenizer.tokenize(input);
        string result;
        // Reserve BOS/EOS and keep the middle prediction across 16-token overlaps.
        constexpr size_t window=254, overlap=16;
        for (size_t start=0;start<pieces.size();start+=window-overlap) {
            size_t end=std::min(start+window,pieces.size());
            vector<int> ids{1};
            for (size_t i=start;i<end;++i) ids.push_back(pieces[i].id);
            ids.push_back(2);
            auto [post,caps]=predict(ids);
            bool last=end==pieces.size();
            for (size_t i=start+(start?overlap/2:0);i<end-(last?0:overlap/2);++i) {
                auto piece=pieces[i];
                size_t row=i-start+1;
                auto label=post.data<uint32_t>()[row];
                for (size_t j=piece.begin;j<piece.end;++j) {
                    if (!j) continue;
                    unsigned char c=input[j];
                    size_t k=j-piece.begin;
                    if (k<16 && caps.data<bool>()[row*16+k]) c=std::toupper(c);
                    result+=char(c);
                    if (c==' ') continue;
                    // Never punctuate inside an already formatted number, price or time.
                    if (j+1<input.size() && input[j+1]!=' ' &&
                        (std::isdigit(c) || std::isdigit(static_cast<unsigned char>(input[j+1])))) continue;
                    if (label==1) result+='.';
                    else if (j+1==piece.end && label>=2 && label<=4) result+=".,?"[label-2];
                }
            }
            if (last) break;
        }
        return result;
    }
};

FullStop::FullStop(const Assets& assets):impl(std::make_unique<Impl>(assets)) {}
FullStop::~FullStop()=default;
string FullStop::format(const string& text) const { return impl->format(text); }
} // namespace hearsay
