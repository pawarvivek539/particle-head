"""GPU picture: grade the footage, light the room, draw the particles, bloom."""
import numpy as np
from .media import UserError

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

QUAD = """#version 330
out vec2 uv; void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); uv=p; gl_Position=vec4(p*2.-1.,0,1);}"""

DOT_V = """#version 330
in vec3 pos; in float lum; in float away; in float seed;
uniform vec2 res, centre; uniform float ppc, dot_px, energy; out float a;
void main(){
  float z=70./(70.-pos.z); vec2 px=centre+vec2(pos.x,-pos.y)*ppc*z;
  gl_Position=vec4(px/res*2.-1.,0,1); gl_Position.y*=-1.;
  float s=dot_px*z*(.62+.75*seed*seed)*(1.+.35*away);
  gl_PointSize=max(s*2.+1.5,2.); a=lum*min(1.,s);
}"""
DOT_F = """#version 330
in float a; out vec4 c; uniform vec3 tint;
void main(){ float r=length(gl_PointCoord-.5)*2.; float m=smoothstep(1.,.45,r); c=vec4(tint*a*m,1); }"""

# Each loose dot draws the short curl of current it is sitting in.
FIL_V = """#version 330
in vec3 pos; in float lum; in float away; in float seed;
uniform vec2 res, centre; uniform float ppc, dot_px, time, grow; out float a; out float side;
const int S=12;
vec3 f(vec3 p){ p+=vec3(0,0,time*.35);
  return vec3(sin(p.y*2.3+1.7*sin(p.z*1.9+p.x*.8))+cos(p.z*3.1+p.x*1.2),
              sin(p.z*2.1+1.9*sin(p.x*2.2+p.y*.7))+cos(p.x*2.9+p.z*1.1),
              sin(p.x*2.5+1.6*sin(p.y*2.0+p.z*.9))+cos(p.y*3.3+p.y*.4)); }
vec2 P(vec3 p){ return centre+vec2(p.x,-p.y)*ppc*70./(70.-p.z); }
void main(){
  int j=gl_VertexID/2; side=float(gl_VertexID%2)*2.-1.;
  float len=grow*away*(.35+1.5*seed); vec3 p=pos, q=pos;
  for(int i=0;i<=j;i++){ q=p; p+=f(p*1.15)*len/float(S)*.62; }
  vec2 A=P(q),B=P(p),d=B-A; float l=length(d); d=l>1e-4?d/l:vec2(1,0);
  float t=float(j)/float(S), w=dot_px*(1.-.55*t)*.85+.7;
  vec2 px=A+vec2(-d.y,d.x)*side*w;
  gl_Position=vec4(px/res*2.-1.,0,1); gl_Position.y*=-1.;
  a=lum*2.6*(1.-t*.8)*smoothstep(.05,.35,away*grow);
}"""
FIL_F = """#version 330
in float a; in float side; out vec4 c; uniform vec3 tint;
void main(){ c=vec4(tint*a*smoothstep(1.,.3,abs(side)),1); }"""

INK_V = """#version 330
in vec4 seg; in vec4 col; in float rad; uniform vec2 res; out vec2 p; flat out vec4 s; flat out vec4 k; flat out float r;
void main(){ vec2 a=seg.xy,b=seg.zw,d=b-a; float l=max(length(d),1e-3); d=l>1e-2?d/l:vec2(1,0); vec2 n=vec2(-d.y,d.x);
  float e=rad+2.; vec2 q=vec2(gl_VertexID%2,gl_VertexID/2);
  p=mix(a-d*e,b+d*e,q.x)+n*e*(q.y*2.-1.); s=seg;k=col;r=rad;
  gl_Position=vec4(p/res*2.-1.,0,1); gl_Position.y*=-1.; }"""
INK_F = """#version 330
in vec2 p; flat in vec4 s; flat in vec4 k; flat in float r; out vec4 c;
void main(){ vec2 a=s.xy,b=s.zw,d=b-a; float t=clamp(dot(p-a,d)/max(dot(d,d),1e-4),0.,1.);
  float m=clamp(r+.5-length(p-a-d*t),0.,1.)*k.a; c=vec4(k.rgb*m,m); }"""

DOWN = """#version 330
in vec2 uv; out vec4 c; uniform sampler2D t; uniform vec2 px;
void main(){ vec3 s=texture(t,uv).rgb*4.;
 for(int i=0;i<4;i++){vec2 o=vec2(i%2,i/2)*2.-1.; s+=texture(t,uv+o*px).rgb*2.; s+=texture(t,uv+vec2(i<2?o.x*2.:0.,i<2?0.:o.x*2.)*px).rgb;}
 c=vec4(s/16.,1); }"""
UP = """#version 330
in vec2 uv; out vec4 c; uniform sampler2D t; uniform vec2 px; uniform float g;
void main(){ vec3 s=vec3(0); for(int i=-1;i<2;i++)for(int j=-1;j<2;j++) s+=texture(t,uv+vec2(i,j)*px).rgb*float((2-abs(i))*(2-abs(j)));
 c=vec4(s/16.*g,1); }"""

COMP = """#version 330
in vec2 uv; out vec4 c;
uniform sampler2D src, matte, glow, bloom, ink, cap;
uniform vec2 res, sres, off, centre; uniform float zoom, ppc, energy, dim, flash, presence, frame, fade0, fade1, capa;
uniform vec3 tint;
vec3 lin(vec3 x){ return mix(x/12.92,pow((x+.055)/1.055,vec3(2.4)),step(.04045,x)); }
vec3 enc(vec3 x){ x=clamp(x,0.,1.); return mix(x*12.92,1.055*pow(x,vec3(1./2.4))-.055,step(.0031308,x)); }
float luma(vec3 x){ return dot(x,vec3(.2126,.7152,.0722)); }
uint h(uvec3 v){ v=v*1664525u+1013904223u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; v^=v>>16u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; return v.x^v.z; }
float rnd(float k){ return float(h(uvec3(gl_FragCoord.xy,frame*7.+k))&65535u)/65535.; }
float person(vec2 s){ float m=0.; for(int i=-2;i<3;i++)for(int j=-2;j<3;j++) m+=texture(matte,s+vec2(i,j)/256.*.55).r; return smoothstep(.25,.8,m/25.); }
void main(){
  vec2 px=vec2(uv.x,1.-uv.y)*res, s=(px-off)/zoom/sres;
  vec3 col=vec3(0); float P=0.;
  if(all(greaterThan(s,vec2(0)))&&all(lessThan(s,vec2(1)))){ col=lin(texture(src,s).rgb); P=person(s); }
  // --- grade: cool deep room, natural skin
  float L=luma(col);
  vec3 room=mix(vec3(L),col,.42)*vec3(.80,.98,1.22);
  room=pow(max(room,0.),vec3(1.12))*mix(1.,.24,dim);
  vec3 me=mix(vec3(L),col,1.08)*vec3(1.05,1.,.97);
  me=me*1.12; me=me*(1.+.35*me)/(1.+.55*me)*mix(1.,.86,dim);
  me=mix(me*vec3(.86,.96,1.10),me,smoothstep(.0,.10,L));
  vec3 g=mix(room,me,P);
  // --- the cloud is a light source
  float D=length(px-centre)/(ppc*20.);
  float fall=1./(1.+D*D*1.15);
  float power=(.16+1.55*energy)*presence;
  g+=(col*.85+.0015)*tint*power*fall*mix(1.5,1.9,P);
  // --- vignette
  vec2 v=(uv-.5)*vec2(1.,.9); g*=1.-.85*pow(dot(v,v)*1.75,1.25);
  if(fade1>fade0) g*=smoothstep(fade0,fade1,px.y/res.y);
  // --- light on top
  vec3 e=texture(glow,uv).rgb+texture(bloom,uv).rgb;
  g+=vec3(.0011,.0014,.0019);
  float m=max(e.r,max(e.g,e.b));
  vec3 hot=mix(e/max(m,1e-5),vec3(1.,1.,.80),smoothstep(1.2,6.,m)*.55)*(1.-exp(-m*1.15));
  g=g*(1.-.75*(1.-exp(-m*.9)))+hot;
  g+=tint*flash;
  vec4 k=texture(ink,uv); vec3 o=enc(g); o=o*(1.-k.a)+k.rgb;
  vec4 t=texture(cap,vec2(uv.x,1.-uv.y)); o=o*(1.-t.a*capa)+t.rgb*capa;
  float n=(rnd(1.)+rnd(2.)-1.); o+=n*(.010+.012*(1.-luma(o)))+ (rnd(3.)-.5)/255.;
  c=vec4(o,1);
}"""


def context():
    import moderngl
    err = []
    for kw in ({}, {"backend": "egl"}):
        try:
            c = moderngl.create_context(standalone=True, require=330, **kw)
            return c
        except Exception as e:                              # moderngl raises plain Exceptions here
            err.append(str(e))
    raise UserError("No OpenGL 3.3 available (" + "; ".join(err) + ").\n"
                    "On Linux without a GPU:  sudo apt install libegl1 libgl1-mesa-dri  and run again.")


class Renderer:
    def __init__(self, size, src_size, n, tint, caption=None):
        import moderngl
        self.gl = gl = context(); self.m = moderngl
        self.size, self.src_size = size, src_size
        if max(size) > gl.info["GL_MAX_TEXTURE_SIZE"]:
            raise UserError(f"This GPU cannot draw {size[0]}x{size[1]}. Add  --size 1080")
        self.k = min(size) / 1080
        P = lambda v, f: gl.program(vertex_shader=v, fragment_shader=f)
        self.p = dict(dot=P(DOT_V, DOT_F), fil=P(FIL_V, FIL_F), ink=P(INK_V, INK_F),
                      down=P(QUAD, DOWN), up=P(QUAD, UP), comp=P(QUAD, COMP))
        gl.enable(moderngl.PROGRAM_POINT_SIZE)
        def tex(s, comp=4, dt="f2"):
            t = gl.texture(s, comp, dtype=dt); t.repeat_x = t.repeat_y = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR); return t
        self.src = tex(src_size, 3, "f1"); self.matte = tex((256, 256), 1, "f1")
        self.src.repeat_x = self.matte.repeat_x = False
        self.glow = tex(size); self.fglow = gl.framebuffer([self.glow])
        self.inkt = tex(size, 4, "f1"); self.fink = gl.framebuffer([self.inkt])
        self.mips = []; s = size
        for _ in range(7):
            s = (max(2, s[0] // 2), max(2, s[1] // 2)); t = tex(s); self.mips.append((s, t, gl.framebuffer([t])))
        self.out = gl.framebuffer([gl.texture(size, 3)])
        self.buf = gl.buffer(reserve=n * 24, dynamic=True)
        fmt = ["pos", "lum", "away", "seed"]
        self.vdot = gl.vertex_array(self.p["dot"], [(self.buf, "3f 1f 1f 1f", *fmt)])
        self.fbuf = gl.buffer(reserve=n * 24, dynamic=True)
        self.vfil = gl.vertex_array(self.p["fil"], [(self.fbuf, "3f 1f 1f 1f/i", *fmt)])
        self.ibuf = gl.buffer(reserve=64 * 36, dynamic=True)
        self.vink = gl.vertex_array(self.p["ink"], [(self.ibuf, "4f 4f 1f/i", "seg", "col", "rad")])
        self.q = {k: gl.vertex_array(self.p[k], []) for k in ("down", "up", "comp")}
        self.seed = np.random.default_rng(21).random(n).astype("f4")
        self.tint = np.array(tint, "f4")
        self.cap = tex(size, 4, "f1"); self.set_caption(caption)

    def set_caption(self, rgba):
        a = np.zeros((self.size[1], self.size[0], 4), "u1") if rgba is None else rgba
        self.cap.write(a.tobytes()); self.capa = 1. if rgba is not None else 0.

    def set(self, prog, **kw):
        p = self.p[prog]
        for k, v in kw.items():
            if k in p: p[k].value = tuple(map(float, v)) if np.ndim(v) else v

    def ink(self, hand, present, openness, zoom, off):
        if present < .02: return 0
        h = hand[:, :2] * zoom + off; r = self.k; rows = []
        dark, white = (0, 0, 0, .35 * present), (1, 1, 1, .92 * present)
        tint = np.r_[np.clip(self.tint, 0, 1) ** (1 / 2.2), present]
        for a, b in BONES: rows.append([*h[a], *h[b], *white[:3], .72 * present, .85 * r])
        rows.append([*h[4], *h[8], *tint[:3], present * (.9 - .5 * openness), 1.5 * r])
        for i in range(21):
            rows.append([*h[i], *h[i], *dark, 4.6 * r])
            rows.append([*h[i], *h[i], *(tint if i in (4, 8) else white), (4.4 if i in (4, 8) else 3.1) * r])
        self.ibuf.write(np.array(rows, "f4").tobytes()); return len(rows)

    def frame(self, src, matte, pos, lum, away, *, centre, ppc, energy, time, idx, zoom=1., off=(0, 0),
              hand=None, present=0., openness=0., dim=1., flash=0., presence=1., fade=(0, 0), capa=None, dot=1.,
              grow=1.):
        gl, m = self.gl, self.m
        self.src.write(src); self.matte.write(matte)
        v = np.empty((len(pos), 6), "f4")
        v[:, :3], v[:, 3], v[:, 4], v[:, 5] = pos, lum, away, self.seed
        self.buf.write(v.tobytes())
        W, H = self.size; common = dict(res=self.size, centre=centre, ppc=ppc, dot_px=1.12 * self.k * dot,
                                        tint=self.tint, energy=energy, time=time, grow=grow)
        self.fglow.use(); gl.clear(); gl.enable(m.BLEND); gl.blend_func = m.ONE, m.ONE
        self.set("dot", **common); self.vdot.render(m.POINTS, len(pos))
        f = v[::3]; f = f[(f[:, 4] * grow > .06) & (f[:, 3] > .01)]
        if len(f):
            self.fbuf.write(f.tobytes()); self.set("fil", **common)
            self.vfil.render(m.TRIANGLE_STRIP, 26, instances=len(f))
        self.fink.use(); gl.clear(); n = 0
        if hand is not None: n = self.ink(hand, present, openness, zoom, np.array(off))
        if n:
            gl.blend_func = m.ONE, m.ONE_MINUS_SRC_ALPHA
            self.set("ink", res=self.size); self.vink.render(m.TRIANGLE_STRIP, 4, instances=n)
        gl.disable(m.BLEND)
        prev = self.glow; ps = self.size
        for s, t, fb in self.mips:
            fb.use(); prev.use(0); self.set("down", px=(1 / ps[0], 1 / ps[1])); self.q["down"].render(m.TRIANGLES, 3)
            prev, ps = t, s
        gl.enable(m.BLEND); gl.blend_func = m.ONE, m.ONE
        for i in range(len(self.mips) - 1, 0, -1):
            s, t, _ = self.mips[i]; self.mips[i - 1][2].use(); t.use(0)
            self.set("up", px=(1 / s[0], 1 / s[1]), g=.72); self.q["up"].render(m.TRIANGLES, 3)
        gl.disable(m.BLEND)
        # half-size bloom, scaled down so dots stay crisp when calm
        b = self.mips[0][1]
        self.out.use()
        for i, t in enumerate((self.src, self.matte, self.glow, b, self.inkt, self.cap)): t.use(i)
        for i, k in enumerate(("src", "matte", "glow", "bloom", "ink", "cap")): self.p["comp"][k].value = i
        self.set("comp", res=self.size, sres=self.src_size, off=off, centre=centre, zoom=zoom, ppc=ppc, energy=energy,
                 dim=dim, flash=flash, presence=presence, frame=float(idx), fade0=fade[0], fade1=fade[1],
                 capa=self.capa if capa is None else capa, tint=self.tint)
        self.q["comp"].render(m.TRIANGLES, 3)
        a = np.frombuffer(self.out.read(components=3, alignment=1), "u1").reshape(H, W, 3)
        return a[::-1]
