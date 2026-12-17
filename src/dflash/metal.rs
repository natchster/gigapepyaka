pub(super) const DYNAMIC_CONVOLUTION: &str = r#"
// Grouped dynamic convolution arithmetic adapted from oMLX (Apache-2.0).
uint e = thread_position_in_grid.x;
uint c = e % H;
uint t = (e / H) % L;
uint g = c / GS;
T acc = T(0);
for (int o = 0; o < KS; ++o) {
    T xv = int(t) >= o ? x[e - uint(o) * H] : T(0);
    T k = static_cast<T>(
        float(base[(SIDE * KS + o) * H + c]) +
        float(dyn[(t * KS + o) * G + g]));
    T prod = static_cast<T>(float(k) * float(xv));
    acc = static_cast<T>(float(acc) + float(prod));
}
out[e] = acc;
"#;
