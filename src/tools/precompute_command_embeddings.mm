// Build-only, linked against the same matcher and tokenizer as the embedded engine.
#include "shared.hpp"
#include <fstream>
#include <iostream>

static std::vector<std::byte> load(const char* path) {
    std::ifstream input(path,std::ios::binary|std::ios::ate);
    input.exceptions(std::ios::failbit|std::ios::badbit);
    std::vector<std::byte> bytes(input.tellg());
    input.seekg(0);
    input.read(reinterpret_cast<char*>(bytes.data()),bytes.size());
    return bytes;
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    try {
        hearsay::Semantic::buildIndex(load(argv[1]),load(argv[2]),argv[3]);
        std::cout << hearsay::Json(hearsay::zipformerHints);
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Cannot build command index: "<<e.what()<<'\n';
        return 1;
    }
}
