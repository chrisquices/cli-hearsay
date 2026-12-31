#include "shared.hpp"
#include <algorithm>
#include <cmath>

namespace hearsay {
UnigramTokenizer::UnigramTokenizer(Bytes data,int first) {
    auto entries=Json::parse(data.begin(),data.end());
    int id=first;
    for (const auto& entry:entries) {
        auto piece=entry.at(0).get<string>();
        longest=std::max(longest,piece.size());
        vocab.emplace(piece,Token{id++,entry.at(1).get<float>()});
    }
}

// Keep source spans so unknowns survive formatting.
vector<UnigramTokenizer::Piece> UnigramTokenizer::tokenize(const string& input) const {
    struct Path { float score=-INFINITY; size_t start=0; int id=0; };
    vector<Path> best(input.size()+1);
    best[0].score=0;
    for (size_t i=0;i<input.size();++i) {
        for (size_t n=1;n<=std::min(longest,input.size()-i);++n) {
            auto it=vocab.find(input.substr(i,n));
            if (it==vocab.end() && n!=1) continue;
            auto token=it==vocab.end() ? Token{0,-100.f} : it->second;
            float score=best[i].score+token.score;
            if (score>best[i+n].score) best[i+n]={score,i,token.id};
        }
    }
    vector<Piece> pieces;
    for (size_t end=input.size();end;end=best[end].start)
        pieces.push_back({best[end].id,best[end].start,end});
    std::reverse(pieces.begin(),pieces.end());
    return pieces;
}

} // namespace hearsay
