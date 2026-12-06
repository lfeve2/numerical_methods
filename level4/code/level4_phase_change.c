/**
# Level 4 - Rising vapour bubble with interfacial condensation (2D planar)

Fully coupled model: hydrodynamics + heat transfer + phase change.

## Scales (all variables below are dimensionless)
lengths / D, times / (D/U0) with U0 = sqrt(g D), pressure / (rho_l U0^2),
T -> (T - T_inf)/(T_sat,ref - T_inf), densities / rho_l, mdot / (rho_l U0).

D = 1 (R0 = 0.5), rho_l = 1, rho_v = 1/1000, mu_l = 1/Ga,
mu_v = 1/(100 Ga), sigma = 1/Bo, alpha_l = 1/(Ga Pr).

## Equations solved
* div u = mdot (1/rho_v - 1/rho_l) delta_Gamma         (volume source)
* rho Du/Dt = -grad p + div(2 mu D) + rho g + f_sigma + f_recoil
* dT/dt + u.grad T = div(alpha_l grad T)    in the liquid
  T = T_sat = 1 + Cl (p_v - p_ref)        in the vapour (saturated)
* Stefan condition (mdot > 0 = evaporation, mdot < 0 = condensation):
  mdot [1 + EcL/2 (w_v^2 - w_l^2)] = (rho_v/rho_l) Ja alpha_l dT/dn_l
  with w_k = mdot/rho_k the normal velocity of phase k relative to the
  interface, and n_l the normal pointing into the liquid.
* Recoil: p_v - p_l = sigma kappa - mdot^2 (1/rho_v - 1/rho_l).

Ja is the *bubble* Jakob number Ja = rho_l cp_l dT / (rho_v L_v), the same
definition as in Level 3. (The definition Ja_2 = cp_l dT / L_v gives Ja_2 = Ja rho_v/rho_l.)

## Numerical method (Basilisk)
* VOF (f = 1 liquid, f = 0 vapour), reduced gravity, balanced-force CSF.
* Interfacial mass flux from a second-order one-sided liquid-side gradient
  measured from the PLIC interface (T = T_sat on the interface).
* The volume source is moved into the pure-vapour cells adjacent to the
  interface, so that the VOF interface is advected with the *liquid*
  velocity; the interface then moves by the remaining -mdot/rho_l term.
* The divergence constraint is imposed in the projection step:
  div u_f^{n+1} = S exactly (Poisson for an expansion potential phi).
* Open top boundary (p = 0, outflow/inflow), free-slip walls elsewhere:
  the liquid that fills the condensed volume enters through the top.

## Command line
  ./level4 [LEVEL] [Ga] [Bo] [Pr] [Ja] [Cl] [EcL] [casename] [recoil] [L0] [y_init] [snap_dt]
*/

#include "navier-stokes/centered.h"

// Harmonic mean for the dynamic viscosity
#define mu(f) (1./(clamp(f,0,1)*(1./mu1 - 1./mu2) + 1./mu2))
#include "two-phase.h"
#include "tension.h"
#include "reduced.h"
#include "tracer.h"
#include "diffusion.h"

#define BASE_OUTDIR "output"

#define RHOR 1000.
#define MUR  100.
#define R0   0.5

// Thresholds on the volume fraction
#define F_INT 1e-6   // interface cells: F_INT < f < 1 - F_INT
#define F_VAP 1e-2

#ifndef LOG_EVERY
#define LOG_EVERY 5
#endif   // "pure vapour" cells: f < F_VAP

scalar T[];
scalar * tracers = {T};

scalar m_dot[];      // interfacial mass flux mdot* (per unit interface area)
scalar s_gamma[];    // interfacial length per cell volume (delta_Gamma)
scalar S_div[];      // volume source  div u = S  (placed in the vapour)
scalar phi_s[];      // expansion potential: lap(phi_s) = S_div
scalar phi_r[];      // recoil pressure jump mdot^2 (1/rho_v - 1/rho_l)

// Dimensionless parameters (reference case)
double Ga    = 50.0;
double Bo    = 4.0;
double Pr    = 1.0;
double Ja    = 0.60;
double Cl    = 0.02;
double EcL   = 1e-4;
double recoil_factor = 1.0;   // 1 = recoil pressure on, 0 = off

double domain_size = 32.0;
double y_init = 6.0;    // initial height: far enough from the closed bottom wall
double snap_dt = 0.1;   // time between VTU snapshots
double t_end  = 25.0;

// Thickness of the initial thermal boundary layer (resolution independent)
double delta_T0 = 0.1;

int LEVEL = 11;
char casename[128] = "ref";
char outdir[1024];

// Bubble state shared between events
double T_sat  = 1.0;    // uniform saturation temperature of the bubble
double p_vap  = 0.0;    // mean vapour pressure (relative to p_ref)
double mdot_int  = 0.;  // integral of mdot over the interface
double source_int = 0.; // integral of S_div over the domain
double source_placed_ratio = 1.; // fraction of the source placed in vapour cells

mgstats mgphi;

// Open top boundary, free-slip walls on the other sides (Basilisk default)
u.n[top]  = neumann(0.);
p[top]    = dirichlet(0.);
pf[top]   = dirichlet(0.);
phi_s[top] = dirichlet(0.);

void output_vtu_ascii (scalar * list, vector * vlist, FILE * fp) {
  int ncells = 0;
  foreach() ncells++;
  int npoints = 4 * ncells;

  fprintf (fp, "<?xml version=\"1.0\"?>\n");
  fprintf (fp, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
  fprintf (fp, "  <UnstructuredGrid>\n");
  fprintf (fp, "    <Piece NumberOfPoints=\"%d\" NumberOfCells=\"%d\">\n", npoints, ncells);

  fprintf (fp, "      <Points>\n");
  fprintf (fp, "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
  foreach() {
    double x0 = x - Delta/2., x1 = x + Delta/2.;
    double y0 = y - Delta/2., y1 = y + Delta/2.;
    fprintf (fp, "          %g %g 0 %g %g 0 %g %g 0 %g %g 0\n",
             x0, y0, x1, y0, x1, y1, x0, y1);
  }
  fprintf (fp, "        </DataArray>\n");
  fprintf (fp, "      </Points>\n");

  fprintf (fp, "      <Cells>\n");
  fprintf (fp, "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
  for (int i = 0; i < ncells; i++) {
    int o = 4 * i;
    fprintf (fp, "          %d %d %d %d\n", o, o + 1, o + 2, o + 3);
  }
  fprintf (fp, "        </DataArray>\n");
  fprintf (fp, "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
  for (int i = 0; i < ncells; i++) fprintf (fp, "          %d\n", 4 * (i + 1));
  fprintf (fp, "        </DataArray>\n");
  fprintf (fp, "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
  for (int i = 0; i < ncells; i++) fprintf (fp, "          9\n");
  fprintf (fp, "        </DataArray>\n");
  fprintf (fp, "      </Cells>\n");

  fprintf (fp, "      <CellData Scalars=\"scalars\">\n");
  for (scalar s in list) {
    fprintf (fp, "        <DataArray type=\"Float64\" Name=\"%s\" format=\"ascii\">\n", s.name);
    foreach() fprintf (fp, "          %g\n", s[]);
    fprintf (fp, "        </DataArray>\n");
  }
  for (vector v in vlist) {
    fprintf (fp, "        <DataArray type=\"Float64\" Name=\"%s\" NumberOfComponents=\"3\" format=\"ascii\">\n", v.x.name);
    foreach() fprintf (fp, "          %g %g 0\n", v.x[], v.y[]);
    fprintf (fp, "        </DataArray>\n");
  }
  fprintf (fp, "      </CellData>\n");
  fprintf (fp, "    </Piece>\n");
  fprintf (fp, "  </UnstructuredGrid>\n");
  fprintf (fp, "</VTKFile>\n");
}

int main (int argc, char * argv[]) {
  if (argc > 1)  LEVEL = atoi (argv[1]);
  if (argc > 2)  Ga    = atof (argv[2]);
  if (argc > 3)  Bo    = atof (argv[3]);
  if (argc > 4)  Pr    = atof (argv[4]);
  if (argc > 5)  Ja    = atof (argv[5]);
  if (argc > 6)  Cl    = atof (argv[6]);
  if (argc > 7)  EcL   = atof (argv[7]);
  if (argc > 8)  strncpy (casename, argv[8], 127);
  if (argc > 9)  recoil_factor = atof (argv[9]);
  if (argc > 10) domain_size   = atof (argv[10]);
  if (argc > 11) y_init        = atof (argv[11]);
  if (argc > 12) snap_dt       = atof (argv[12]);

  snprintf (outdir, sizeof(outdir), "%s/%s", BASE_OUTDIR, casename);
  char cmd[1100];
  snprintf (cmd, sizeof(cmd), "mkdir -p \"%s\"", outdir);
  system (cmd);

  size (domain_size);
  origin (-L0/2., 0.);
  init_grid (64);

  rho1 = 1.;
  rho2 = 1. / RHOR;
  mu1  = 1. / Ga;
  mu2  = 1. / (MUR * Ga);
  f.sigma = 1. / Bo;

  // Reduced gravity: p is the pressure minus the liquid hydrostatic pressure,
  // referenced at the initial bubble height (p_ref = liquid pressure at y_init).
  G.y = -1.;
  Z.y = y_init;

  TOLERANCE = 1e-5;

  fprintf (stderr, "# Level 4 | LEVEL=%d L0=%g dx_min=%g (D/dx=%g) | Ga=%g Bo=%g Pr=%g "
           "Ja=%g Cl=%g EcL=%g recoil=%g y_init=%g snap_dt=%g\n",
           LEVEL, domain_size, domain_size/(1 << LEVEL), (1 << LEVEL)/domain_size,
           Ga, Bo, Pr, Ja, Cl, EcL, recoil_factor, y_init, snap_dt);
  run();
}

/**
## Initial condition
Saturated vapour at rest; liquid at T = 0 with a thin conductive boundary
layer of physical thickness delta_T0 (independent of the grid). The
vapour starts at its saturation temperature including the Laplace
overpressure 2/(Bo D) of the 2D bubble. */

event init (t = 0) {
  refine (sq(x) + sq(y - y_init) - sq(R0 + 0.3) < 0 && level < LEVEL);
  fraction (f, sq(x) + sq(y - y_init) - sq(R0));

  T_sat = 1. + Cl * (1. / (Bo * R0));
  foreach() {
    double r = sqrt (sq(x) + sq(y - y_init));
    T[] = r <= R0 ? T_sat : T_sat * erfc ((r - R0) / delta_T0);
    m_dot[] = s_gamma[] = S_div[] = phi_s[] = phi_r[] = 0.;
  }
}

/**
## Saturation temperature (Clausius-Clapeyron)
The vapour density is negligible, so the pressure inside the bubble is
uniform and the interface is saturated at T_sat = 1 + Cl (p_v - p_ref).
Integrating the normal-stress jump p_v - p_l = kappa/Bo - recoil along the
closed interface, with the 2D identity  int_Gamma kappa dl = 2 pi, gives

  p_v = <p_l>_Gamma + 2 pi / (Bo L_Gamma) - <mdot^2> (1/rho_v - 1/rho_l)

where <p_l>_Gamma = -(y_Gamma - y_init) is the liquid hydrostatic pressure
averaged along the interface (p_ref = liquid pressure at y_init).
The liquid dynamic pressure is not included: it contains the inertial
pressure of the inflow (proportional to 1/dt at start-up), which makes an
explicit Clausius-Clapeyron coupling unstable. Its size is O(U^2/2), i.e. a
correction of order Cl/2 on T_sat. The vapour pressure computed by the
Navier-Stokes solver is still logged (p_vnum) as a consistency check. */

double p_vap_num = 0.;

void update_saturation (void) {
  double LG = 0., yG = 0., m2 = 0.;
  foreach (reduction(+:LG) reduction(+:yG) reduction(+:m2))
    if (f[] > F_INT && f[] < 1. - F_INT) {
      coord m = interface_normal (point, f);
      double nn = 0.;
      foreach_dimension()
        nn += fabs (m.x);
      if (nn > 0.) {
        foreach_dimension()
          m.x /= nn;
        coord pc;
        double alpha = plane_alpha (f[], m);
        double dl = plane_area_center (m, alpha, &pc) * Delta;
        LG += dl;
        yG += (y + pc.y * Delta) * dl;
        m2 += sq(m_dot[]) * dl;
      }
    }

  if (LG > 0.) {
    yG /= LG;
    m2 /= LG;
    p_vap = - (yG - y_init) + 2. * M_PI / (Bo * LG)
      - recoil_factor * m2 * (1. / rho2 - 1. / rho1);
    T_sat = 1. + Cl * p_vap;
  }

  // Diagnostic: vapour pressure from the Navier-Stokes solution
  double pv = 0., vol = 0.;
  foreach (reduction(+:pv) reduction(+:vol))
    if (f[] < F_VAP) {
      double dv = (1. - f[]) * dv();
      pv  += (p[] + rho2 * G.y * (y - Z.y)) * dv;
      vol += dv;
    }
  if (vol > 0.)
    p_vap_num = pv / vol;
}

/**
## Heat transfer and interfacial mass flux

1. Implicit diffusion. The vapour (f < 1/2) is kept at T_sat with an
   implicit penalisation inside the solve, then exactly reset.
2. mdot* from the Stefan condition, with a second-order one-sided gradient
   along the normal, starting from the PLIC interface (where T = T_sat). */

event tracer_diffusion (i++) {
  update_saturation ();

  double alpha_l = 1. / (Ga * Pr);
  double lambda = 1e3 / dt;
  scalar r_pen[], b_pen[];
  foreach() {
    bool vap = f[] < 0.5;
    r_pen[] = vap ? lambda * T_sat : 0.;
    b_pen[] = vap ? - lambda : 0.;
  }
  face vector D[];
  foreach_face()
    D.x[] = alpha_l * fm.x[];
  diffusion (T, dt, D, r = r_pen, beta = b_pen);

  foreach()
    if (f[] < 0.5)
      T[] = T_sat;

  // Interfacial mass flux
  double inv_rho_diff = 1. / rho2 - 1. / rho1;
  double coef = (rho2 / rho1) * Ja * alpha_l;
  foreach() {
    m_dot[] = 0.;
    s_gamma[] = 0.;
    if (f[] > F_INT && f[] < 1. - F_INT) {
      coord m = interface_normal (point, f);   // points towards the vapour
      double nn = 0.;
      foreach_dimension()
        nn += fabs (m.x);
      if (nn > 0.) {
        foreach_dimension()
          m.x /= nn;
        double alpha = plane_alpha (f[], m);
        coord pc;
        double seg = plane_area_center (m, alpha, &pc); // length / Delta
        double mn = sqrt (sq(m.x) + sq(m.y));
        coord nl = {- m.x / mn, - m.y / mn};            // into the liquid

        // Interface point (PLIC segment centre)
        double xi = x + pc.x * Delta, yi = y + pc.y * Delta;
        double h = 1.5 * Delta;
        double T1 = interpolate (T, xi + h * nl.x, yi + h * nl.y);
        double T2 = interpolate (T, xi + 2. * h * nl.x, yi + 2. * h * nl.y);
        double dTdn;
        if (T1 != nodata && T2 != nodata)
          dTdn = (- 3. * T_sat + 4. * T1 - T2) / (2. * h);
        else if (T1 != nodata)
          dTdn = (T1 - T_sat) / h;
        else
          dTdn = 0.;

        // Stefan condition with the latent kinetic-energy correction,
        // w_k = mdot / rho_k (normal velocity relative to the interface)
        double J = coef * dTdn, md = J;
        for (int k = 0; k < 20; k++) {
          double kin = 1. + 0.5 * EcL * sq(md) * (1. / sq(rho2) - 1. / sq(rho1));
          md = J / kin;
        }
        m_dot[] = md;
        s_gamma[] = seg / Delta;
      }
    }
  }

  /**
  Interface motion relative to the liquid: df/dt = -mdot/rho_l delta_Gamma.
  The (much larger) motion due to the vapour volume change is produced by the
  liquid inflow driven by the volume source below. */

  foreach()
    if (m_dot[])
      f[] = clamp (f[] - m_dot[] / rho1 * s_gamma[] * dt, 0., 1.);

  /**
  Volume source S = mdot (1/rho_v - 1/rho_l) delta_Gamma, moved from each
  interface cell into its pure-vapour neighbours (3x3 stencil), then
  rescaled so that its integral is exactly conserved. */

  scalar q[], nvap[];
  foreach() {
    q[] = m_dot[] * inv_rho_diff * s_gamma[] * dv(); // volume rate of the cell
    int nv = 0;
    if (q[])
      for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
          if ((a || b) && f[a,b] < F_VAP)
            nv++;
    nvap[] = nv;
  }

  double qtot = 0., qplaced = 0.;
  foreach (reduction(+:qtot) reduction(+:qplaced)) {
    qtot += q[];
    S_div[] = 0.;
    if (f[] < F_VAP) {
      double s = 0.;
      for (int a = -1; a <= 1; a++)
        for (int b = -1; b <= 1; b++)
          if ((a || b) && nvap[a,b] > 0.)
            s += q[a,b] / nvap[a,b];
      S_div[] = s / dv();
      qplaced += s;
    }
  }
  double scale = fabs (qplaced) > 1e-30 ? qtot / qplaced : 0.;
  foreach()
    S_div[] *= scale;
  source_int = qplaced * scale;
  source_placed_ratio = fabs (qtot) > 1e-30 ? source_int / qtot : 1.;

  /**
  If the bubble has become too small to contain pure-vapour cells, the
  remaining vapour volume is removed directly (vapour-side interface speed). */

  if (fabs (qtot) > 1e-30 && source_int == 0.)
    foreach()
      if (m_dot[])
        f[] = clamp (f[] - m_dot[] / rho2 * s_gamma[] * dt, 0., 1.);

  double mi = 0.;
  foreach (reduction(+:mi))
    mi += m_dot[] * s_gamma[] * dv();
  mdot_int = mi;
}

/**
## Recoil pressure
Interfacial force written exactly like surface tension in Basilisk
(iforce.h): the potential phi = p_l - p_v jump receives
+mdot^2 (1/rho_v - 1/rho_l). */

event acceleration (i++) {
  if (recoil_factor == 0.)
    return 0;
  double inv_rho_diff = 1. / rho2 - 1. / rho1;
  foreach()
    phi_r[] = recoil_factor * sq(m_dot[]) * inv_rho_diff;  // 0 away from the interface

  /* Note: phi_r is zero (not nodata) outside interface cells, so that the
     ghost values interpolated by the tree at resolution boundaries stay
     bounded. */
  face vector av = a;
  foreach_face() {
    if (f[] != f[-1] && fm.x[] > 0.) {
      double phif =
        (phi_r[] && phi_r[-1]) ? (phi_r[] + phi_r[-1]) / 2. :
        phi_r[] ? phi_r[] : phi_r[-1];
      av.x[] += alpha.x[] / fm.x[] * phif * (f[] - f[-1]) / Delta;
    }
  }
}

/**
## Projection with a volume source
We want div u_f^{n+1} = S. The library projection solves
div(alpha grad p) = div(u_f*)/dt. Removing grad(phi_s) (with lap phi_s = S)
before it and adding it back after gives
div(alpha grad p) = (div u_f* - S)/dt and div u_f^{n+1} = S:
the pressure is the one of the constrained problem. */

event projection (i++) {
  mgphi = poisson (phi_s, S_div, tolerance = TOLERANCE / 10.);
  foreach_face()
    uf.x[] -= fm.x[] * face_gradient_x (phi_s, 0);
}

event end_timestep (i++) {
  foreach_face()
    uf.x[] += fm.x[] * face_gradient_x (phi_s, 0);
}

event adapt (i++) {
  adapt_wavelet ({f, u.x, u.y, T}, (double[]){1e-3, 5e-3, 5e-3, 5e-3},
                 LEVEL, 5);
}

event snapshot_vtu (t = 0; t += snap_dt; t <= t_end) {
  int step = (int) round (t / snap_dt);
  char path[1100];
  snprintf (path, sizeof(path), "%s/bubble_%04d.vtu", outdir, step);
  FILE * fp = fopen (path, "w");
  if (fp) {
    output_vtu_ascii ((scalar *){f, T, p, m_dot, S_div}, (vector *){u}, fp);
    fclose (fp);
  }
}

/**
## Diagnostics
* Aire, V_rat: vapour area and A/A0 (2D: R_eq/R0 = sqrt(V_rat)).
* dAdt_pred = (1/rho_v) int_Gamma mdot dl : rate of change of the bubble
  area predicted by the Stefan flux (mass-balance check against dAire/dt).
* L_G: interface length (PLIC), mdot_tot = int_Gamma mdot dl.
* Nu = <-dT/dn> D_eq / (T_sat - T_inf), D_eq = 2 R_eq.
* Tsat, p_v: saturation temperature and vapour pressure (Clausius-Clapeyron);
  p_vnum: vapour pressure of the Navier-Stokes solution (check).
* src_err: relative error between int S dV and int mdot(1/rho_v-1/rho_l) dl. */

event logfile (i += LOG_EVERY; t <= t_end) {
  double umax = 0., smax = 0., mmax = 0.;
  double sb = 0., xb = 0., yb = 0., vbx = 0., vby = 0., t_bubble = 0.;
  double LG = 0., qn = 0.;
  int ncells = 0;
  double alpha_l = 1. / (Ga * Pr);
  double coef = (rho2 / rho1) * Ja * alpha_l;

  foreach (reduction(+:xb) reduction(+:yb) reduction(+:vbx) reduction(+:vby)
           reduction(+:sb) reduction(+:t_bubble) reduction(+:LG)
           reduction(+:qn) reduction(+:ncells)
           reduction(max:umax) reduction(max:smax) reduction(max:mmax)) {
    double dv = (1. - f[]) * dv();
    sb  += dv;
    xb  += x * dv;
    yb  += y * dv;
    vbx += u.x[] * dv;
    vby += u.y[] * dv;
    t_bubble += T[] * dv;
    LG  += s_gamma[] * dv();
    // conductive flux -dT/dn recovered from mdot (exact inverse when EcL -> 0)
    qn  += - m_dot[] / coef * s_gamma[] * dv();
    ncells++;
    double un = sqrt (sq(u.x[]) + sq(u.y[]));
    if (un > umax) umax = un;
    if (fabs (S_div[]) > smax) smax = fabs (S_div[]);
    if (fabs (m_dot[]) > mmax) mmax = fabs (m_dot[]);
  }

  double inv_sb = sb > 1e-12 ? 1. / sb : 0.;
  xb *= inv_sb; yb *= inv_sb; vbx *= inv_sb; vby *= inv_sb; t_bubble *= inv_sb;

  double Mxx = 0., Myy = 0.;
  foreach (reduction(+:Mxx) reduction(+:Myy))
    if (f[] < 0.5) {
      double dv = (1. - f[]) * dv();
      Mxx += sq(x - xb) * dv;
      Myy += sq(y - yb) * dv;
    }

  double V_ratio = sb / (M_PI * sq(R0));
  double R_eq = R0 * sqrt (max (V_ratio, 0.));
  double aspect_ratio = (V_ratio > 0.02 && Myy > 1e-12) ? sqrt (Mxx / Myy) : 1.;
  double q_mean = LG > 1e-12 ? qn / LG : 0.;
  double Nu = (T_sat > 1e-6) ? q_mean * 2. * R_eq / T_sat : 0.;
  double Re = vby * Ga;
  double dAdt_pred = mdot_int / rho2;
  double src_ref = mdot_int * (1. / rho2 - 1. / rho1);
  double src_err = fabs (src_ref) > 1e-14 ? (source_int - src_ref) / src_ref : 0.;

  fprintf (stderr, "t= %8.4f | dt= %8.2e | n= %7d | Aire= %10.5e | V_rat= %8.5f | "
           "Pos_x= %9.5e | Pos_y= %9.5e | Vel_x= %9.5e | Vel_y= %9.5e | Re= %7.3f | Chi= %6.3f | "
           "T_b= %7.4f | Tsat= %8.5f | p_v= %9.5f | p_vnum= %9.5f | L_G= %9.5e | mdot_tot= %10.5e | "
           "dAdt_pred= %10.5e | src_err= %8.1e | Nu= %7.3f | umax= %8.3e | Smax= %8.3e | mdmax= %8.3e | mgp= %d | mgphi= %d\n",
           t, dt, ncells, sb, V_ratio, xb, yb, vbx, vby, Re, aspect_ratio,
           t_bubble, T_sat, p_vap, p_vap_num, LG, mdot_int, dAdt_pred, src_err, Nu,
           umax, smax, mmax, mgp.i, mgphi.i);
  fflush (stderr);

  if (t > 0.1 && V_ratio < 0.005) {
    fprintf (stderr, "# STOP: total collapse at t = %g\n", t);
    return 1;
  }
  if (yb > L0 - 2.) {
    fprintf (stderr, "# STOP: bubble close to the top boundary at t = %g\n", t);
    return 1;
  }
}
