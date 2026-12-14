// Exact normalized-Levenshtein >= 0.8 filter with a lossless trigram bound.
// Build: g++ -O3 -std=c++17 -fopenmp edit80_filter.cpp -o edit80_filter
// Run: edit80_filter references.txt queries.txt flags.bin threads
// Each output byte is 1 iff any reference has distance*5 <= max(lengths).
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

static std::vector<std::string> read(const char* path) {
    std::ifstream f(path); if (!f) throw std::runtime_error(path);
    std::vector<std::string> out; std::string s;
    while (std::getline(f,s)) { if (!s.empty() && s.back()=='\r') s.pop_back();
        if(s.empty()) throw std::runtime_error("Empty sequence"); out.push_back(s); }
    return out;
}
static int distance(const std::string& a,const std::string& b) {
    const int n=a.size();
    if(!n) return b.size();
    if(n>63) {
        std::vector<int> p(n+1),q(n+1);for(int i=0;i<=n;++i)p[i]=i;
        for(size_t j=0;j<b.size();++j){q[0]=j+1;for(int i=1;i<=n;++i)
            q[i]=std::min({p[i]+1,q[i-1]+1,p[i-1]+(a[i-1]!=b[j])});p.swap(q);}
        return p[n];
    }
    uint64_t peq[256]={};for(int i=0;i<n;++i)peq[(unsigned char)a[i]]|=uint64_t(1)<<i;
    uint64_t pv=~uint64_t(0),mv=0,high=uint64_t(1)<<(n-1);int score=n;
    for(unsigned char c:b){uint64_t eq=peq[c],xv=eq|mv,xh=(((eq&pv)+pv)^pv)|eq;
        uint64_t ph=mv|~(xh|pv),mh=pv&xh;
        if(ph&high)++score;else if(mh&high)--score;
        ph=(ph<<1)|1;mh<<=1;pv=mh|~(xv|ph);mv=ph&xv;
    }return score;
}
static std::vector<std::pair<int,int>> grams(const std::string& s) {
    std::vector<int> g;for(size_t i=2;i<s.size();++i)
        g.push_back((s[i-2]-'A')*676+(s[i-1]-'A')*26+s[i]-'A');
    std::sort(g.begin(),g.end());std::vector<std::pair<int,int>> out;
    for(int k:g){if(k<0||k>=17576)throw std::runtime_error("Non-uppercase sequence");
        if(!out.empty()&&out.back().first==k)++out.back().second;else out.push_back({k,1});}
    return out;
}
int main(int argc,char**argv){
    if(argc!=5){std::cerr<<"references queries flags threads\n";return 2;}
    auto refs=read(argv[1]),queries=read(argv[2]);
    std::unordered_set<std::string> exact(refs.begin(),refs.end());
    std::array<std::vector<std::pair<int,int>>,17576> postings;
    int maxlen=0;for(size_t j=0;j<refs.size();++j){maxlen=std::max(maxlen,int(refs[j].size()));
        for(auto g:grams(refs[j]))postings[g.first].push_back({int(j),g.second});}
    int maxquery=0;for(const auto&q:queries)maxquery=std::max(maxquery,int(q.size()));
    std::vector<std::vector<int>> fallback(maxquery+1);
    for(int n=1;n<=maxquery;++n)for(size_t j=0;j<refs.size();++j){
        int m=refs[j].size(),l=std::max(n,m),k=l/5;
        if(std::abs(n-m)<=k && std::max(0,l-2)-3*k<=0)fallback[n].push_back(j);}
    std::vector<unsigned char> flags(queries.size(),0);std::atomic<size_t> done{0},hits{0};
    omp_set_num_threads(std::stoi(argv[4]));
    #pragma omp parallel
    {
        std::vector<unsigned short> counts(refs.size());std::vector<unsigned char> tested(refs.size());
        #pragma omp for schedule(dynamic,128)
        for(size_t i=0;i<queries.size();++i){
            const auto&q=queries[i];int n=q.size();bool hit=exact.find(q)!=exact.end();
            if(!hit){
                std::fill(counts.begin(),counts.end(),0);std::fill(tested.begin(),tested.end(),0);
                // If max(n,m)-2-3*k <= 0, the trigram bound cannot exclude a pair.
                for(int j:fallback[n]){if(hit)break;tested[j]=1;
                    hit=distance(q,refs[j])<=std::max(n,int(refs[j].size()))/5;}
                auto qg=grams(q);
                std::sort(qg.begin(),qg.end(),[&](auto a,auto b){return postings[a.first].size()<postings[b.first].size();});
                for(auto g:qg){if(hit)break;
                    for(auto post:postings[g.first]){int j=post.first;if(tested[j])continue;
                        int m=refs[j].size(),l=std::max(n,m),k=l/5;
                        if(std::abs(n-m)>k)continue;
                        counts[j]+=std::min(g.second,post.second);
                        if(counts[j]>=std::max(0,l-2)-3*k){tested[j]=1;
                            if(distance(q,refs[j])<=k){hit=true;break;}}
                    }
                }
            }
            flags[i]=hit;if(hit)++hits;
            auto d=++done;if(d%1000000==0){
                #pragma omp critical
                std::cerr<<"checked "<<d<<"/"<<queries.size()<<" matched "<<hits.load()<<"\n";
            }
        }
    }
    std::ofstream f(argv[3],std::ios::binary);if(!f)throw std::runtime_error("Cannot write flags");
    f.write(reinterpret_cast<const char*>(flags.data()),flags.size());if(!f)throw std::runtime_error("Flag write failed");
    std::cerr<<"complete "<<done<<" matched "<<hits<<"\n";
}
