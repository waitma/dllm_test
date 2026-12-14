// Exact indel-aware, representative-centered clustering of observed CDR tuples.
// Build: g++ -O3 -std=c++17 -fopenmp cluster_vhh_cdr_edit.cpp -o cluster_vhh_cdr_edit
// Run: cluster_vhh_cdr_edit sorted_input.txt identity_percent mapping.u32 [threads]
// Input: CDR3 or CDR1|CDR2|CDR3, sorted and unique. Each loop independently
// requires 100*Levenshtein <= (100-percent)*max(lengths). No length equality.
// Dynamic segment indexes are lossless: for a reference of length m, any
// qualifying query has distance <= floor((100-percent)*m/percent). Partition
// into k+1 blocks; at least one block survives unchanged within +/-k positions.
// For CDR1|CDR2 the same bound on their total length follows by summing the two
// per-loop bounds. Pick the cheaper of that index and CDR3, then verify ALL loops.
// Hash collisions only add candidates. Greedy representative order is fixed.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

static constexpr uint64_t BASE = 11400714819323198485ULL;
static std::array<uint64_t, 1025> powers;
static uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Hashes {
    std::vector<uint64_t> prefix;
    explicit Hashes(const std::string &s): prefix(s.size()+1) {
        for (size_t i=0;i<s.size();++i) prefix[i+1]=prefix[i]*BASE+static_cast<unsigned char>(s[i])+1;
    }
    uint64_t key(int begin,int length,int reference_length,int block) const {
        const auto h=prefix[begin+length]-prefix[begin]*powers[length];
        return mix(h)^mix((uint64_t(reference_length)<<32)|uint32_t(block));
    }
};
struct Pattern {
    const std::string &sequence;
    std::array<uint64_t,26> masks{};
    explicit Pattern(const std::string &s): sequence(s) {
        if (s.size()<=63) for (size_t i=0;i<s.size();++i) masks[s[i]-'A']|=uint64_t(1)<<i;
    }
    int distance(const std::string &b) const {
        const int n=sequence.size();
        if (!n) return b.size();
        if (n>63) {
            std::vector<int> old(n+1),next(n+1);
            for(int i=0;i<=n;++i) old[i]=i;
            for(size_t j=0;j<b.size();++j) {
                next[0]=j+1;
                for(int i=1;i<=n;++i) next[i]=std::min({old[i]+1,next[i-1]+1,old[i-1]+(sequence[i-1]!=b[j])});
                old.swap(next);
            }
            return old[n];
        }
        uint64_t pv=~uint64_t(0),mv=0,high=uint64_t(1)<<(n-1); int score=n;
        for(unsigned char c:b) {
            uint64_t eq=masks[c-'A'],xv=eq|mv,xh=(((eq&pv)+pv)^pv)|eq;
            uint64_t ph=mv|~(xh|pv),mh=pv&xh;
            if(ph&high) ++score; else if(mh&high) --score;
            ph=(ph<<1)|1;mh<<=1;pv=mh|~(xv|ph);mv=ph&xv;
        }
        return score;
    }
};
using Index = std::unordered_map<uint64_t,std::vector<uint32_t>>;
static std::vector<uint64_t> query_keys(const std::string &s,int percent,bool combined) {
    const int total=s.size()-(combined?1:0), deficit=100-percent;
    const int minimum=(percent*total+99)/100,maximum=100*total/percent;
    Hashes hashes(s); std::vector<uint64_t> keys;
    for(int m=std::max(1,minimum);m<=maximum;++m) {
        const int radius=deficit*m/percent, length=m+(combined?1:0),blocks=radius+1;
        if(std::abs(int(s.size())-length)>radius) continue;
        for(int b=0;b<blocks;++b) {
            const int begin=length*b/blocks,end=length*(b+1)/blocks,width=end-begin;
            if(width<1) throw std::runtime_error("empty reference segment");
            for(int start=std::max(0,begin-radius);start<=std::min(int(s.size())-width,begin+radius);++start)
                keys.push_back(hashes.key(start,width,length,b));
        }
    }
    std::sort(keys.begin(),keys.end());keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
    return keys;
}
static size_t cost(const Index &index,const std::vector<uint64_t> &keys) {
    size_t out=0;
    for(auto key:keys) {auto hit=index.find(key);if(hit!=index.end()) out+=hit->second.size();}
    return out;
}
static void insert(Index &index,const std::string &s,uint32_t id,int percent,bool combined) {
    const int total=s.size()-(combined?1:0),blocks=(100-percent)*total/percent+1,length=s.size();
    Hashes hashes(s);
    for(int b=0;b<blocks;++b) {
        const int begin=length*b/blocks,end=length*(b+1)/blocks;
        if(begin==end) throw std::runtime_error("empty stored segment");
        index[hashes.key(begin,end-begin,length,b)].push_back(id);
    }
}
static bool matches(const std::vector<std::string> &parts,const std::vector<std::string> &other,
                    const std::vector<Pattern> &patterns,int percent,bool h3_first) {
    for(size_t rank=0;rank<parts.size();++rank) {
        const size_t k=h3_first?(rank+parts.size()-1)%parts.size():rank;
        const auto &a=parts[k],&b=other[k];const int longest=std::max(a.size(),b.size());
        if(100*std::abs(int(a.size())-int(b.size()))>(100-percent)*longest||
           100*patterns[k].distance(b)>(100-percent)*longest) return false;
    }
    return true;
}
int main(int argc,char **argv) {
    if(argc!=4&&argc!=5) {std::cerr<<"input identity_percent output.u32 [threads]\n";return 2;}
    const int percent=std::stoi(argv[2]);
    const int threads=argc==5?std::stoi(argv[4]):4;
    if(threads<1||threads>64) throw std::runtime_error("threads must be1..64");
    omp_set_num_threads(threads);
    if(percent<60||percent>100) throw std::runtime_error("identity must be60..100");
    powers[0]=1;for(size_t i=1;i<powers.size();++i) powers[i]=powers[i-1]*BASE;
    std::ifstream input(argv[1]);if(!input) throw std::runtime_error("cannot open input");
    std::vector<std::vector<std::string>> loops;std::vector<std::string> combined;
    std::string s,previous;
    while(std::getline(input,s)) {
        if(!s.empty()&&s.back()=='\r') s.pop_back();
        if(s.empty()||s.size()>512||(!previous.empty()&&previous>=s)) throw std::runtime_error("input must be sorted, unique and nonempty");
        std::vector<std::string> parts;size_t begin=0,end;
        while((end=s.find('|',begin))!=std::string::npos) {parts.push_back(s.substr(begin,end-begin));begin=end+1;}
        parts.push_back(s.substr(begin));
        if(parts.size()!=1&&parts.size()!=3) throw std::runtime_error("expected one or three loops");
        if(!loops.empty()&&parts.size()!=loops[0].size()) throw std::runtime_error("mixed loop counts");
        for(const auto &part:parts) for(char c:part) if(c<'A'||c>'Z') throw std::runtime_error("noncanonical alphabet");
        for(const auto &part:parts) if(part.empty()) throw std::runtime_error("empty loop");
        combined.push_back(parts.size()==3?parts[0]+"|"+parts[1]:std::string());
        loops.push_back(std::move(parts));previous=s;
    }
    if(loops.empty()) throw std::runtime_error("empty input");
    std::vector<uint32_t> mapping(loops.size());
    std::vector<std::vector<uint32_t>> thread_seen(threads,std::vector<uint32_t>(loops.size()));
    Index h3,first_two;
    h3.reserve(loops.size());if(loops[0].size()==3) first_two.reserve(loops.size());
    uint64_t representatives=0,candidates=0,indel_members=0;
    // Search the frozen earlier-representative index in parallel. Fold each
    // small batch in original order, checking all newly kept representatives
    // from that batch. This preserves the exact sequential greedy kept set.
    for(uint32_t start=0;start<loops.size();start+=256) {
        const uint32_t end=std::min(size_t(start)+256,loops.size());
        std::vector<uint32_t> old_hits(end-start);
        std::vector<uint64_t> checks(end-start);
        #pragma omp parallel for schedule(dynamic,1)
        for(uint32_t id=start;id<end;++id) {
            const auto &parts=loops[id];const bool triple=parts.size()==3;
            auto keys=query_keys(parts.back(),percent,false);const Index *index=&h3;
            if(triple) {
                auto alternative=query_keys(combined[id],percent,true);
                if(cost(first_two,alternative)<cost(h3,keys)) {keys.swap(alternative);index=&first_two;}
            }
            std::vector<Pattern> patterns;for(const auto &part:parts) patterns.emplace_back(part);
            auto &seen=thread_seen[omp_get_thread_num()];uint32_t found=id;uint64_t checked=0;
            for(auto key:keys) {
                auto hit=index->find(key);if(hit==index->end()) continue;
                for(uint32_t rep:hit->second) {
                    if(seen[rep]==id+1) continue;seen[rep]=id+1;++checked;
                    if(matches(parts,loops[rep],patterns,percent,index==&first_two)) {found=rep;break;}
                }
                if(found!=id) break;
            }
            old_hits[id-start]=found;checks[id-start]=checked;
        }
        std::vector<uint32_t> local;
        for(uint32_t id=start;id<end;++id) {
            const auto &parts=loops[id];uint32_t found=old_hits[id-start];candidates+=checks[id-start];
            if(found==id) {
                std::vector<Pattern> patterns;for(const auto &part:parts) patterns.emplace_back(part);
                for(uint32_t rep:local) {
                    ++candidates;
                    if(matches(parts,loops[rep],patterns,percent,true)) {found=rep;break;}
                }
            }
            mapping[id]=found;
            if(found==id) {
                ++representatives;local.push_back(id);insert(h3,parts.back(),id,percent,false);
                if(parts.size()==3) insert(first_two,combined[id],id,percent,true);
            } else {
                bool different_length=false;
                for(size_t k=0;k<parts.size();++k) different_length|=parts[k].size()!=loops[found][k].size();
                if(different_length) ++indel_members;
            }
        }
        if(end/25000!=start/25000||end==loops.size()) std::cerr<<"checked "<<end<<"/"<<loops.size()<<" representatives "<<representatives<<" candidates "<<candidates<<" different_length_members "<<indel_members<<'\n';
    }
    std::ofstream output(argv[3],std::ios::binary);if(!output) throw std::runtime_error("cannot open output");
    output.write(reinterpret_cast<const char*>(mapping.data()),mapping.size()*sizeof(uint32_t));
    if(!output) throw std::runtime_error("mapping write failed");
    std::cerr<<"complete "<<loops.size()<<" representatives "<<representatives<<" candidates "<<candidates<<" different_length_members "<<indel_members<<'\n';
}
