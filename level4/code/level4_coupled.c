#include "navier-stokes/centered.h"

// Moyenne harmonique pour la viscosite dynamique
#define mu(f) (1./(clamp(f,0,1)*(1./mu1 - 1./mu2) + 1./mu2))
#include "two-phase.h"
#include "tension.h"
#include "reduced.h"
#include "curvature.h"
#include "tracer.h"
#include "diffusion.h"

#define BASE_OUTDIR "output"

#define RHOR 1000.
#define MUR  100.

scalar T[];
scalar * tracers = {T};

scalar m_dot[];
scalar div_u[];
scalar p_recoil[];

// Parametres adimensionnes (Niveau 4)
double Ga    = 50.0;
double Bo    = 4.0;
double Pr    = 1.0;
double Ja    = 0.60;
double Cl    = 0.02;   // Clausius-Clapeyron
double EcL   = 1e-4;   // Coefficient d'energie cinetique latente
double p_ref = 0.0;    // Pression de reference adimensionnelle p_ref*

// Facteur d'activation / ponderation de la pression de recul (1.0 = actif)
double recoil_factor = 1.0;

double y_init = 3.0;

int LEVEL = 8;
char casename[128] = "level4_convergent";
char outdir[1024];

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
  if (argc > 1) LEVEL = atoi (argv[1]);
  if (argc > 2) Ga    = atof (argv[2]);
  if (argc > 3) Bo    = atof (argv[3]);
  if (argc > 4) Pr    = atof (argv[4]);
  if (argc > 5) Ja    = atof (argv[5]);
  if (argc > 6) Cl    = atof (argv[6]);
  if (argc > 7) EcL   = atof (argv[7]);
  if (argc > 8) strncpy (casename, argv[8], 127);
  if (argc > 9) recoil_factor = atof (argv[9]);

  snprintf (outdir, sizeof(outdir), "%s/%s", BASE_OUTDIR, casename);
  char cmd[1100];
  snprintf (cmd, sizeof(cmd), "mkdir -p \"%s\"", outdir);
  system (cmd);

  // Echelle adimensionnelle x* = x / D, D = 2 * R0 => rayon initial R0* = 0.5
  size (16.0);
  origin (-L0/2., 0.);
  init_grid (1 << min(LEVEL, 7));

  // Proprietes adimensionnelles : rho_l* = 1, rho_v* = 1/1000, mu_l* = 1/Ga, mu_v* = 1/(100*Ga), sigma* = 1/Bo
  rho1 = 1.0;
  rho2 = 1.0 / RHOR;
  mu1  = 1.0 / Ga;
  mu2  = 1.0 / (MUR * Ga);
  f.sigma = 1.0 / Bo;

  // Avec U0 = sqrt(g*D) et x* = x/D, l'acceleration gravitationnelle adimensionnelle vaut -1
  G.y = -1.0;

  p[top]    = dirichlet(0.);  pf[top]    = dirichlet(0.);
  p[bottom] = dirichlet(0.);  pf[bottom] = dirichlet(0.);
  p[left]   = dirichlet(0.);  pf[left]   = dirichlet(0.);
  p[right]  = dirichlet(0.);  pf[right]  = dirichlet(0.);

  TOLERANCE = 1e-5;
  NITERMAX  = 200;
  run();
}

event init (t = 0) {
  refine (sq(x) + sq(y - y_init) - sq(0.85) < 0 && level < LEVEL);
  fraction (f, sq(x) + sq(y - y_init) - sq(0.5));

  double delta_th = 2.0 * (L0 / (1 << LEVEL));

  foreach() {
    p[]        = 0.;
    m_dot[]    = 0.;
    div_u[]    = 0.;
    p_recoil[] = 0.;
    double r = sqrt(sq(x) + sq(y - y_init));
    T[] = 0.5 * (1.0 - tanh((r - 0.5) / delta_th));
  }
  boundary ({p, T, m_dot, div_u, p_recoil});
}

// 1. Diffusion thermique + condition interfaciale Clausius-Clapeyron sur l'interface
event tracer_diffusion (i++) {
  face vector alpha_d[];
  double alpha_star = 1.0 / (Ga * Pr);

  foreach_face()
    alpha_d.x[] = alpha_star;
  boundary ((scalar *){alpha_d});

  diffusion (T, dt, alpha_d);

  scalar kappa[];
  curvature (f, kappa);

  // T_I* = 1 + Cl * (p_l* - p_ref*) avec p_l* = p* + kappa* / Bo
  foreach() {
    if (f[] > 1e-3 && f[] < 1.0 - 1e-3) {
      double k_val = (kappa[] != nodata) ? clamp(kappa[], -20.0, 20.0) : 2.0;
      double p_l   = p[] + k_val / Bo;
      double T_sat = clamp(1.0 + Cl * (p_l - p_ref), 0.85, 1.15);
      double w = 4.0 * f[] * (1.0 - f[]);
      T[] = (1.0 - w) * T[] + w * T_sat;
    }
  }
  boundary ({T});
}

// 2. Flux massique interfacial m_dot*, divergence diagnostique div_u* et pression de recul lissee
event compute_phase_change (i++) {
  double alpha_star   = 1.0 / (Ga * Pr);
  double inv_rho_diff = (1.0 / rho2) - (1.0 / rho1);

  scalar pr_raw[];
  foreach() {
    m_dot[]    = 0.;
    div_u[]    = 0.;
    pr_raw[]   = 0.;
    p_recoil[] = 0.;

    if (f[] > 1e-4 && f[] < 1.0 - 1e-4) {
      // Normale orientee du liquide (f=1) vers la vapeur (f=0)
      coord n = interface_normal (point, f);
      double mag = 0.;
      foreach_dimension()
        mag += sq(n.x);
      mag = sqrt(mag);

      if (mag > 1e-12) {
        foreach_dimension()
          n.x = -n.x / mag;

        double x_liq = x + 1.5 * Delta * n.x;
        double y_liq = y + 1.5 * Delta * n.y;
        double T_liq = interpolate (T, x_liq, y_liq);
        double T_int = T[];

        double gradTn = (T_liq != nodata) ?
          (T_liq - T_int) / (1.5 * Delta) :
          ((T[1,0] - T[-1,0]) / (2. * Delta) * n.x +
           (T[0,1] - T[0,-1]) / (2. * Delta) * n.y);

        // m_dot* [1 + 0.5*EcL*(u_{v,n}*^2 - u_{l,n}*^2)] = (Ja / (Ga*Pr)) * grad_n T*
        double rhs_flux = Ja * alpha_star * gradTn;
        double un_mean  = u.x[] * n.x + u.y[] * n.y;

        double md = rhs_flux;
        for (int iter = 0; iter < 8; iter++) {
          double jump_un = md * inv_rho_diff;
          double uv_n    = un_mean + 0.5 * jump_un;
          double ul_n    = un_mean - 0.5 * jump_un;
          double kin     = 1.0 + 0.5 * EcL * (sq(uv_n) - sq(ul_n));
          if (kin < 0.2) kin = 0.2;
          md = 0.5 * md + 0.5 * (rhs_flux / kin);
        }

        double gx = (f[1,0] - f[-1,0]) / (2. * Delta);
        double gy = (f[0,1] - f[0,-1]) / (2. * Delta);
        double grad_f_mag = sqrt(sq(gx) + sq(gy));
        double w_band = 4.0 * f[] * (1.0 - f[]);

        m_dot[]  = md;
        div_u[]  = md * inv_rho_diff * grad_f_mag;
        pr_raw[] = recoil_factor * sq(md) * inv_rho_diff * w_band;
      }
    }
  }
  boundary ({m_dot, div_u, pr_raw});

  // Lissage spatial sur 1 passe pour eviter les gradients raides sur maillage adaptatif
  foreach() {
    p_recoil[] = 0.25 * (pr_raw[1,0] + pr_raw[-1,0] + pr_raw[0,1] + pr_raw[0,-1]);
  }
  boundary ({p_recoil});
}

// 3. Terme de pression de recul f_recoil* dans l'equation de quantite de mouvement
event acceleration (i++) {
  if (recoil_factor == 0.0) return 0;

  face vector av = a;

  foreach_face() {
    double rho_f   = 0.5 * (rho(f[]) + rho(f[-1]));
    double grad_pr = (p_recoil[] - p_recoil[-1]) / Delta;
    av.x[] -= grad_pr / rho_f;
  }
  boundary ((scalar *){av});
}

// 4. Terme source de changement de phase sur la fraction volumique f
event end_timestep (i++) {
  foreach() {
    if (f[] > 1e-4 && f[] < 1.0 - 1e-4) {
      double gx = (f[1,0] - f[-1,0]) / (2. * Delta);
      double gy = (f[0,1] - f[0,-1]) / (2. * Delta);
      double grad_f_mag = sqrt(sq(gx) + sq(gy));
      double df = -(m_dot[] / rho1) * grad_f_mag * dt;
      f[] = clamp (f[] + df, 0.0, 1.0);
    }
  }
  boundary ({f});
}

event adapt (i++) {
  double uemax = 5e-3;
  adapt_wavelet ({f, u.x, u.y, T}, (double[]){5e-3, uemax, uemax, 5e-3}, LEVEL, 5);
}

event snapshot_vtu (t = 0; t += 0.5; t <= 25.0) {
  int step = (int) round(t / 0.5);
  char path[1100];
  snprintf (path, sizeof(path), "%s/bubble_%04d.vtu", outdir, step);
  FILE * fp = fopen (path, "w");
  if (fp) {
    output_vtu_ascii ((scalar *){f, T, p, m_dot, div_u, p_recoil}, (vector *){u}, fp);
    fclose (fp);
  }
}

event logfile (i++; t <= 25.0) {
  double sb = 0.;
  double xb = 0., yb = 0.;
  double vbx = 0., vby = 0.;
  double t_bubble = 0.;
  double total_mdot = 0.;
  int ncells = 0;

  foreach(reduction(+:xb) reduction(+:yb)
          reduction(+:vbx) reduction(+:vby)
          reduction(+:sb) reduction(+:t_bubble)
          reduction(+:total_mdot) reduction(+:ncells)) {
    double dv = (1. - f[]) * dv();
    sb += dv;
    xb += x * dv;
    yb += y * dv;
    vbx += u.x[] * dv;
    vby += u.y[] * dv;
    t_bubble += T[] * dv;
    total_mdot += m_dot[] * dv();
    ncells++;
  }

  double inv_sb = (sb > 1e-12) ? (1.0 / sb) : 0.0;
  xb *= inv_sb;
  yb *= inv_sb;
  vbx *= inv_sb;
  vby *= inv_sb;
  t_bubble *= inv_sb;

  double Mxx = 0., Myy = 0.;
  double interfacial_flux = 0.;
  double perimeter = 0.;

  foreach(reduction(+:Mxx) reduction(+:Myy)
          reduction(+:interfacial_flux) reduction(+:perimeter)) {
    if (f[] < 0.5) {
      double dv = (1. - f[]) * dv();
      Mxx += sq(x - xb) * dv;
      Myy += sq(y - yb) * dv;
    }

    if (f[] > 1e-3 && f[] < 1.0 - 1e-3) {
      coord n = interface_normal (point, f);
      double mag = sqrt(sq(n.x) + sq(n.y));
      if (mag > 1e-12) {
        n.x /= mag;
        n.y /= mag;
      }
      double gradTx = (T[1,0] - T[-1,0]) / (2. * Delta);
      double gradTy = (T[0,1] - T[0,-1]) / (2. * Delta);
      double q_n = fabs(gradTx * n.x + gradTy * n.y);
      interfacial_flux += q_n * Delta;
      perimeter += Delta;
    }
  }

  double V_ratio = sb / (M_PI * sq(0.5));
  double aspect_ratio = (V_ratio > 0.02 && Myy > 1e-12) ? sqrt(Mxx / Myy) : 1.0;
  double Nu_mean = (perimeter > 1e-12) ? (interfacial_flux / perimeter) : 0.0;
  double Re = vby * Ga;

  fprintf (stderr, "t= %6.3f | dt= %8.2e | n= %6d | Aire= %8.5e | V_rat= %6.3f | Pos_y= %8.5e | Vel_y= %8.5e | Re= %6.2f | Chi= %6.3f | T_b= %7.4f | mdot_tot= %8.5e | Nu= %6.3f\n",
           t, dt, ncells, sb, V_ratio, yb, vby, Re, aspect_ratio, t_bubble, total_mdot, Nu_mean);
  fflush (stderr);

  if (t > 0.1 && V_ratio < 0.005) {
    fprintf (stderr, "Arret : collapse total atteint a t = %6.3f\n", t);
    return 1;
  }
  if (yb > L0 - 2.0) {
    fprintf (stderr, "Arret : bulle proche du plafond a t = %6.3f\n", t);
    return 1;
  }
  if (t >= 25.0) {
    fprintf (stderr, "Arret : temps final t = %6.3f atteint\n", t);
  }
}

