// Count exact REF support and send possible ALT matches to the original Python scorer.
// At most two substitutions leave one of three disjoint 8-base seeds intact.
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <fstream>
#include <cassert>
using namespace std;
struct Seed {int id,offset; string window; bool ref;};
vector<Seed> table8[65536];
int code(char c){return (c>>1)&3;}
void index_window(int id,string s,bool ref){
    for(int strand=0;strand<2;strand++){
        for(int pos:{0,8,int(s.size())-8}){
            unsigned short h=0;
            for(int i=pos;i<pos+8;i++) h=h*4+code(s[i]);
            table8[h].push_back({id,pos,s,ref});
            if(ref) break;
        }
        reverse(s.begin(),s.end());
        for(char &c:s)c=string("TGAC")[code(c)];
    }
}
int main(int argc,char**argv){
    ifstream f(argv[1]);
    string a,b,s;
    int n=0;
    while(f>>a>>b){index_window(n,a,true);index_window(n,b,false);n++;}
    assert(n==100);
    vector<long> refs(n),last_ref(n),last_alt(n);
    long reads=0;
    while(getline(cin,s)){
        reads++;
        unsigned short h=0;
        for(int j=0;j<int(s.size());j++){
            h=h*4+code(s[j]);
            if(j<7)continue;
            for(const auto &p:table8[h]){
                int left=j-7-p.offset;
                if(left<0||left+p.window.size()>s.size())continue;
                if(p.ref){
                    if(last_ref[p.id]!=reads && !s.compare(left,p.window.size(),p.window)){
                        refs[p.id]++;last_ref[p.id]=reads;
                    }
                }else if(last_alt[p.id]!=reads){
                    int mm=0;
                    for(int k=0;k<int(p.window.size())&&mm<=2;k++)
                        mm+=s[left+k]!=p.window[k];
                    if(mm<=2){cout<<p.id<<" "<<s<<"\n";last_alt[p.id]=reads;}
                }
            }
        }
    }
    for(int i=0;i<n;i++)cout<<i<<" "<<refs[i]<<" "<<reads<<"\n";
}
