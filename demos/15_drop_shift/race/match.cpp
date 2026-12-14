#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
using u32=uint32_t;
using u64=uint64_t;
using u8=uint8_t;
using usize=size_t;
using i64=int64_t;
u64 now_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
// 480 by 270 logical pixels. The top bit marks detached rubble.
void boxfill(std::vector<u32>& p, i64 x, i64 y, i64 w, i64 h, u32 c) {
  auto v = y;
  while (v < y+h) {
    if (v >= 0 && v < 270) {
      auto u = x;
      while (u < x+w) {
        if (u >= 0 && u < 480) { p[static_cast<usize>((v*480+u))] = c; }
        u = u+1;
      }
    }
    v = v+1;
  }
}

void skyline(std::vector<u32>& p) {
  boxfill(p,0,0,480,270,0x101923U);
  for (usize row=36; row<235; ++row) {
    auto y = static_cast<i64>(row);
    auto t = static_cast<u32>((y-36)/4);
    boxfill(p,0,y,480,1,0xce6049U+t*0x010201U);
    for (usize col=0; col<480; ++col) {
      auto dx = (static_cast<i64>(col))-318;
      auto dy = y-110;
      if (dx*dx+dy*dy < 3364 && (y < 121 || y%9 > 1)) { p[row*480ULL+col] = 0xffdb88U; }
    }
  }
  for (usize i=0; i<24; ++i) {
    auto k = static_cast<i64>(i);
    auto x = (k*139)%480;
    auto y = 45+(k*31)%86;
    boxfill(p,x,y,12+k%39,1,0xffac69U);
  }
  for (usize layer=0; layer<2; ++layer) {
    for (usize i=0; i<30; ++i) {
      auto k = static_cast<i64>(i);
      auto x = k*17-6;
      auto h = 17+(k*k*13+k*17)%56;
      auto c = 0xbf6250U;
      auto y = 216-h;
      if (layer == 1ULL) { c = 0x854650U; y = 234-h/2; }
      boxfill(p,x,y,19,h+20,c);
      boxfill(p,x+4,y-5,8,6,c);
      boxfill(p,x+6,y-12,1,10,c);
      for (usize j=0; j<5; ++j) {
        boxfill(p,x+3,y+4+(static_cast<i64>(j))*6,9,1,0xd37856U);
      }
    }
  }
  boxfill(p,0,234,480,36,0x101923U);
  for (usize i=0; i<60; ++i) {
    boxfill(p,(static_cast<i64>(i))*8,234,5,3,0xfbbd54U);
  }
}

void tower(std::vector<u32>& g, i64 x, i64 y, i64 w) {
  boxfill(g,x+w/2,y-24,2,24,0x252538U);
  boxfill(g,x+w/2-1,y-25,4,3,0xfff9cdU);
  boxfill(g,x+9,y-7,w-18,7,0x202233U);
  boxfill(g,x,y,w,204-y,0x182436U);
  boxfill(g,x,y,3,204-y,0x503444U);
  boxfill(g,x+w-2,y,2,204-y,0xffbd68U);
  auto v = y+5;
  while (v < 198) {
    auto u = x+5;
    while (u < x+w-6) {
      auto color = 0x344156U;
      auto t = (u*37+v*v+u*v)%29;
      if (t < 7) { color = 0xffb457U; }
      if (t == 9) { color = 0xffedd0U; }
      if (t > 21) { color = 0x744552U; }
      boxfill(g,u,v,5,5,color);
      u = u+8;
    }
    boxfill(g,x+2,v+7,w-4,1,0x394152U);
    v = v+10;
  }
  boxfill(g,x-3,201,w+6,5,0x202434U);
  for (usize j=0; j<3; ++j) {
    auto base = x+6+(static_cast<i64>(j))*(w-20)/2;
    boxfill(g,base,206,8,28,0x172133U);
    boxfill(g,base+6,206,2,28,0x79404aU);
    boxfill(g,base,217,8,3,0xffcd5bU);
  }
}

i64 reset(std::vector<u32>& g) {
  for (usize i=0; i<129600; ++i) { g[i] = 0U; }
  tower(g,62,124,68);
  tower(g,184,74,92);
  tower(g,346,104,68);
  i64 count = 0;
  for (usize i=0; i<129600; ++i) {
    if (g[i] != 0U) { count = count+1; }
  }
  return count;
}

// Flood from the foundation. Mark visited cells in place, then release
// every remaining island in one pass. Only grounded masonry earns points.
usize anchor(std::vector<u32>& g, std::vector<usize>& q, usize end, usize i) {
  if (g[i] > 0U && g[i] < 0x40000000U) {
    g[i] = g[i] | 0x40000000U;
    q[end] = i;
    return end+1ULL;
  }
  return end;
}

i64 cut(std::vector<u32>& g, std::vector<usize>& q, i64 cx, i64 cy) {
  for (usize i=17280; i<112320; ++i) {
    auto x = static_cast<i64>((i%480ULL)) - cx;
    auto y = static_cast<i64>((i/480ULL)) - cy;
    if (x*x+y*y <= 1156) { g[i] = 0U; }
  }
  auto end = 0ULL;
  for (usize i=111840; i<112320; ++i) { end = anchor(g,q,end,i); }
  auto j = 0ULL;
  while (j < end) {
    auto k = q[j];
    end = anchor(g,q,end,k-480ULL);
    end = anchor(g,q,end,k+480ULL);
    end = anchor(g,q,end,k-1ULL);
    end = anchor(g,q,end,k+1ULL);
    j = j+1ULL;
  }
  for (usize i=17280; i<112320; ++i) {
    if (g[i] >= 0x40000000U) {
      g[i] = g[i] & 0xbfffffffU;
    } else if (g[i] != 0U) {
      g[i] = g[i] | 0x80000000U;
    }
  }
  return static_cast<i64>(end);
}

// Sweep bottom up. Each grain can move at most one row per step.
void fall(std::vector<u32>& g, usize tick) {
  auto y = 232ULL;
  while (y >= 36ULL) {
    for (usize col=1; col<479; ++col) {
      auto x = col;
      if (tick%2ULL == 1ULL) { x = 479ULL-col; }
      auto i = y*480ULL+x;
      if (g[i] >= 0x80000000U) {
        auto dest = i+480ULL;
        auto side = 1ULL;
        if (((i*7919ULL+tick*3571ULL)%101ULL)%2ULL == 0ULL) { side = 0ULL; }
        if (g[dest] != 0U) {
          dest = i+479ULL+side*2ULL;
          if (g[dest] != 0U) { dest = i+481ULL-side*2ULL; }
        }
        if (g[dest] == 0U) {
          g[dest] = g[i];
          g[i] = 0U;
        }
      }
    }
    y = y-1ULL;
  }
}

void ring(std::vector<u32>& p, i64 cx, i64 cy, i64 r, u32 c) {
  auto y = cy-r;
  while (y <= cy+r) {
    auto x = cx-r;
    while (x <= cx+r) {
      auto d = (x-cx)*(x-cx)+(y-cy)*(y-cy);
      if (d <= r*r && d > (r-1)*(r-1) && y >= 36 && y < 234) {
        boxfill(p,x,y,1,1,c);
      }
      x = x+1;
    }
    y = y+1;
  }
}


// Scripted match. Output each RGB frame followed by 3 little endian
// 64 bit values: physics ns, total ns, and percentage demolished.
int main() {

    std::vector<u32> g(129600);
    std::vector<u32> sky(129600);
    std::vector<u32> p(129600);
    std::vector<usize> q(129600);
    std::vector<u8> rgb(388824);
    skyline(sky);
    auto initial = reset(g);
    i64 score = 0;
    auto tick = 0ULL;
    i64 hit = 0;
    i64 hx = 0;
    i64 hy = 0;
    for (usize f=0; f<480; ++f) {
      auto frame = static_cast<i64>(f);
      i64 mx = 230;
      i64 my = 71;
      if (frame > 65) { mx = 96; my = 216; }
      if (frame > 145) { mx = 380; }
      if (frame > 225) { mx = 206; }
      if (frame > 305) { mx = 254; }
      auto start = now_ns();
      if (frame == 54 || frame == 134 || frame == 214 || frame == 294 || frame == 374) {
        auto standing = cut(g,q,mx,my);
        score = (initial-standing)*100/initial;
        hit = frame;
        hx = mx;
        hy = my;
      }
      for (usize step=0; step<4; ++step) {
        fall(g,tick);
        tick = tick+1ULL;
      }
      auto physics = now_ns()-start;
      for (usize i=0; i<129600; ++i) {
        p[i] = sky[i];
        if (g[i] != 0U) { p[i] = g[i] & 0xffffffU; }
      }
      if (score < 70) {
        ring(p,mx,my,35,0x162131U);
        ring(p,mx,my,34,0xfff3cdU);
        boxfill(p,mx-4,my,9,1,0xfff3cdU);
        boxfill(p,mx,my-4,1,9,0xfff3cdU);
      }
      if (hit > 0 && frame-hit < 14) {
        auto age = (frame-hit)*3;
        ring(p,hx,hy,age+5,0xffea91U);
        for (usize j=0; j<54; ++j) {
          auto k = static_cast<i64>(j);
          auto x = hx+(k*37%53-26)*age/16;
          auto y = hy-(k*k%47)*age/12+age*age/16;
          if (y >= 37 && y < 232) { boxfill(p,x,y,2,2,0xffe98aU); }
        }
      }
      auto total = now_ns()-start;
      for (usize i=0; i<129600; ++i) {
        rgb[i*3ULL] = static_cast<u8>((p[i] >> 16U));
        rgb[i*3ULL+1ULL] = static_cast<u8>((p[i] >> 8U));
        rgb[i*3ULL+2ULL] = static_cast<u8>(p[i]);
      }
      for (usize b=0; b<8; ++b) {
        auto shift = (static_cast<u64>(b))*8ULL;
        rgb[388800ULL+b] = static_cast<u8>((physics >> shift));
        rgb[388808ULL+b] = static_cast<u8>((total >> shift));
        rgb[388816ULL+b] = ((static_cast<u64>(score)) >> shift);
      }
      std::fwrite(rgb.data(), 1, rgb.size(), stdout);
    }
    assert(score >= 70);
}
