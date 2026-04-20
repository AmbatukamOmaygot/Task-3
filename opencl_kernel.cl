__kernel void comp_acc(
    __global const double2 *p,
    __global const double *m,
    double G,
    __global double2 *a)
{
    int i = get_global_id(0);
    int N = get_global_size(0);
    double2 ai = (double2)(0.0, 0.0);
    for (int j = 0; j < N; j++) {
        if (i == j) continue;
        double2 dr = (double2)(p[j].x - p[i].x, p[j].y - p[i].y);
        double r2 = dr.x*dr.x + dr.y*dr.y;
        double r3 = r2 * sqrt(r2) + 1e-12;
        double f = G * m[j] / r3;
        ai.x += f * dr.x;
        ai.y += f * dr.y;
    }
    a[i] = ai;
}