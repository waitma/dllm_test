// Exact equal-length Hamming Hobohm-1 clustering of observed CDR strings.
// Build: g++ -O3 -std=c++17 -fopenmp cluster_vhh_cdr.cpp -o cluster_vhh_cdr
// Run: cluster_vhh_cdr sorted_unique_cdrs.txt identity_percent mapping.u32 threads
// Input is one CDR3 or CDR1|CDR2|CDR3 per line. Three-CDR neighbors must satisfy
// the same integer identity cutoff separately in ALL three equal-length loops.
// mapping[i] is an original row index of a retained representative. Non-identical
// lengths remain separate. Distance is integer: 100*d <= (100-percent)*length.
// The radius+1 disjoint-block index is lossless by the pigeonhole principle;
// hash collisions only add candidates, and every hit is verified residue-wise.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

static uint64_t block_hash(const std::string &s, int begin, int end, int block) {
    uint64_t h = 1469598103934665603ULL ^ uint64_t(block + 1);
    for (int i = begin; i < end; ++i) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}
static bool neighbor(const std::string &a, const std::string &b, int radius) {
    if (a.size() != b.size()) return false;
    int d = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i] && ++d > radius) return false;
    return true;
}
static uint64_t context_hash(const std::vector<std::string> &parts, int identity) {
    uint64_t h = 0;
    for (size_t k = 0; k+1 < parts.size(); ++k) {
        h = (h ^ parts[k].size()) * 1099511628211ULL;
        if (parts[k].size() * (100-identity) / 100 == 0)
            for (unsigned char a : parts[k]) h = (h ^ a) * 1099511628211ULL;
    }
    return h;
}
int main(int argc, char **argv) {
    if (argc != 5) { std::cerr << "sequences identity_percent mapping threads\n"; return 2; }
    const int identity = std::stoi(argv[2]);
    if (identity < 50 || identity > 100) throw std::runtime_error("identity outside 50..100");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("input missing");
    std::vector<std::string> seqs;
    std::vector<std::vector<std::string>> loops;
    std::map<int, std::vector<uint32_t>> groups;
    std::string s;
    while (std::getline(input, s)) {
        if (!s.empty() && s.back() == '\r') s.pop_back();
        if (s.empty() || s.size() > 100) throw std::runtime_error("invalid length");
        if (!seqs.empty() && seqs.back() >= s) throw std::runtime_error("input must be sorted and unique");
        std::vector<std::string> parts;
        size_t begin = 0, end;
        while ((end = s.find('|', begin)) != std::string::npos) {
            parts.push_back(s.substr(begin, end-begin)); begin = end+1;
        }
        parts.push_back(s.substr(begin));
        if (parts.size() != 1 && parts.size() != 3) throw std::runtime_error("expected one or three loops");
        for (const auto &p : parts) if (p.empty()) throw std::runtime_error("empty loop");
        groups[parts.back().size()].push_back(seqs.size()); seqs.push_back(s); loops.push_back(parts);
    }
    std::vector<std::pair<int, std::vector<uint32_t>>> jobs(groups.begin(), groups.end());
    std::vector<uint32_t> mapping(seqs.size());
    std::iota(mapping.begin(), mapping.end(), 0);
    uint64_t total_reps = 0;
    omp_set_num_threads(std::stoi(argv[4]));
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_reps)
    for (size_t j = 0; j < jobs.size(); ++j) {
        const int length = jobs[j].first, radius = length * (100 - identity) / 100;
        const int blocks = radius + 1;
        std::unordered_map<uint64_t, std::vector<uint32_t>> index;
        uint64_t representatives = 0;
        for (uint32_t id : jobs[j].second) {
            uint32_t found = id;
            const auto &query = loops[id].back();
            bool needs_index = false;
            for (const auto &part : loops[id]) if (part.size()*(100-identity)/100 > 0) needs_index = true;
            const uint64_t context = context_hash(loops[id],identity);
            if (needs_index) {
                for (int b = 0; b < blocks && found == id; ++b) {
                    auto it = index.find(block_hash(query, length*b/blocks, length*(b+1)/blocks, b)^context);
                    if (it == index.end()) continue;
                    for (uint32_t rep : it->second) {
                        if (loops[id].size() != loops[rep].size()) continue;
                        bool matches = true;
                        for (size_t k = 0; k < loops[id].size(); ++k) {
                            int limit = loops[id][k].size() * (100-identity)/100;
                            if (!neighbor(loops[id][k], loops[rep][k], limit)) { matches = false; break; }
                        }
                        if (matches) { found = rep; break; }
                    }
                }
            }
            mapping[id] = found;
            if (found == id) {
                ++representatives;
                if (needs_index) for (int b = 0; b < blocks; ++b)
                    index[block_hash(query, length*b/blocks, length*(b+1)/blocks, b)^context].push_back(id);
            }
        }
        total_reps += representatives;
        #pragma omp critical
        std::cerr << "identity=" << identity << " length=" << length << " radius=" << radius
                  << " input=" << jobs[j].second.size() << " representatives=" << representatives << '\n';
    }
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<const char *>(mapping.data()), mapping.size()*sizeof(uint32_t));
    if (!output) throw std::runtime_error("mapping write failed");
    std::cerr << "complete input=" << seqs.size() << " representatives=" << total_reps << '\n';
}
