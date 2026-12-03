#include "common.h"
#include <cstdlib>
#include <iostream>
#include <sstream>
using std::vector;
template<class T> bool read_values(vector<T>& data) {
    return bool(std::cin.read(reinterpret_cast<char*>(data.data()), data.size()*sizeof(T)));
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int repeats = std::atoi(argv[1]), tile = std::atoi(argv[2]);
    vector<int> header(4);
    if (!read_values(header)) return 3;
    int h=header[0], rows=header[1], cols=header[2], d=header[3];
    if (h<1 || h>32 || rows<1 || rows>256 || cols<1 || cols>4096 || d<1 || d>128 ||
        repeats<1 || repeats>4096 || tile<1 || tile>128) return 4;
    const int pages=(cols+3)/4;
    vector<int> index(h*pages);
    vector<float> q(h*rows*d), k(h*pages*4*d), v(k.size()), result(q.size());
    if (!read_values(index)||!read_values(q)||!read_values(k)||!read_values(v)) return 5;
    for (int i: index) if (i<0 || i>=pages) return 6;
    for (int i=0;i<repeats;i++) attention(q.data(),k.data(),v.data(),index.data(),result.data(),h,rows,cols,d,tile);
    std::cout.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
    return std::cout ? 0 : 7;
}
