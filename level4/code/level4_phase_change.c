#include "navier-stokes/centered.h"

// Harmonic mean for viscosity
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

// Parametres adimensionnes (Niveau 4)
double Ga  = 50.0;
double Bo  = 4.0;
double Pr  = 1.0;
double Ja  = 0.60;
double Cl  = 0.02;  // Clausius-Clapeyron
double EcL = 1e-4;  // Energie cinetique latente

double y_init = 3.0;

int LEVEL = 8;
char casename[128] = "level4_collapse";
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

  snprintf (outdir, sizeof(outdir), "%s/%s", BASE_OUTDIR, casename);
  char cmd[1100];
  snprintf (cmd, sizeof(cmd), "mkdir -p \"%s\"", outdir);
  system (cmd);

  size (16.0);
  origin (-L0/2., 0.);
  init_grid (64);

  rho1 = 1.;
  rho2 = 1. / RHOR;
  mu1  = 1. / Ga;
  mu2  = 1. / (MUR * Ga);
  f.sigma = 1. / Bo;

  // Gravite reduite : applique la poussee d'Archimede uniquement a l'interface
  G.y = -1.;

  p[top]    = dirichlet(0.);  pf[top]    = dirichlet(0.);
  p[bottom] = dirichlet(0.);  pf[bottom] = dirichlet(0.);
  p[left]   = dirichlet(0.);  pf[left]   = dirichlet(0.);
  p[right]  = dirichlet(0.);  pf[right]  = dirichlet(0.);

  TOLERANCE = 1e-4;
  run();
}

event init (t = 0) {
  refine (sq(x) + sq(y - y_init) - sq(0.75) < 0 && level < LEVEL);
  fraction (f, sq(x) + sq(y - y_init) - sq(0.5));

  double delta_th = 2.0 * (L0 / (1 << LEVEL));

  foreach() {
    p[]     = 0.;
    double r = sqrt(sq(x) + sq(y - y_init));
    T[]     = 0.5 * (1.0 - tanh((r - 0.5) / delta_th));
    m_dot[] = 0.;
    div_u[] = 0.;
  }
}

// 1. Diffusion thermique + Condition d'interface de Clausius-Clapeyron
event tracer_diffusion (i++) {
  face vector alpha_d[];
  double alpha1 = 1.0 / (Ga * Pr);
  double alpha2 = alpha1;

  foreach_face() {
    double ff = (f[] + f[-1]) / 2.;
    alpha_d.x[] = ff * alpha1 + (1. - ff) * alpha2;
  }

  diffusion (T, dt, alpha_d);

  scalar kappa[];
  curvature (f, kappa);

  // T_I* = 1 + Cl * (p_l* - p_ref*) avec p_l* - p_ref* = p_dyn - (y - y_init) + (kappa - 2)/Bo
  foreach() {
    if (f[] < 0.5) {
      double k_val = (kappa[] != nodata) ? kappa[] : 2.0;
      k_val = clamp (k_val, -20.0, 20.0);
      double dp_hydro = - (y - y_init);
      double dp_cap   = (k_val - 2.0) / Bo;
      double T_sat_local = 1.0 + Cl * (dp_hydro + dp_cap);
      T[] = clamp (T_sat_local, 0.2, 1.5);
    }
  }
  boundary ({T});
}

// 2. Calcul du flux massique interfacial m_dot (echantillonnage unilateral cote liquide + EcL)
event compute_phase_change (i++) {
  double alpha_l = 1.0 / (Ga * Pr);
  double inv_rho_diff = (1.0 / rho2) - (1.0 / rho1); // 999

  foreach() {
    m_dot[] = 0.;
    div_u[] = 0.;

    if (f[] > 1e-4 && f[] < 1.0 - 1e-4) {
      coord n = interface_normal (point, f);
      double mag = 0.;
      foreach_dimension()
        mag += sq(n.x);
      mag = sqrt(mag);

      if (mag > 0.) {
        foreach_dimension()
          n.x = - n.x / mag;

        double x_liq = x + 1.5 * Delta * n.x;
        double y_liq = y + 1.5 * Delta * n.y;
        double T_liq = interpolate (T, x_liq, y_liq);
        double T_int = T[];
        double gradTn = (T_liq != nodata) ? (T_liq - T_int) / (1.5 * Delta) :
                        ((T[1,0] - T[-1,0]) / (2. * Delta) * n.x +
                         (T[0,1] - T[0,-1]) / (2. * Delta) * n.y);

        double m0 = Ja * alpha_l * gradTn;
        double un_mean = u.x[] * n.x + u.y[] * n.y;

        double md = m0;
        for (int iter = 0; iter < 5; iter++) {
          double jump_un = md * inv_rho_diff;
          double uv_n = un_mean + 0.5 * jump_un;
          double ul_n = un_mean - 0.5 * jump_un;
          double kin_factor = 1.0 + 0.5 * EcL * (sq(uv_n) - sq(ul_n));
          if (kin_factor > 0.2)
            md = m0 / kin_factor;
        }

        m_dot[] = md;
        div_u[] = m_dot[] * inv_rho_diff / Delta;
      }
    }
  }
  boundary ({m_dot, div_u});
}

// 3. Pression de recul (force dirigee vers l'interieur de la bulle, sans saut 1/rho2)
event acceleration (i++) {
  face vector av = a;
  double inv_rho_diff = (1.0 / rho2) - (1.0 / rho1);
  double rho_mean = 0.5 * (rho1 + rho2);

  scalar p_recoil[];
  foreach()
    p_recoil[] = sq(m_dot[]) * inv_rho_diff;
  boundary ({p_recoil});

  foreach_face() {
    double pr_f = 0.5 * (p_recoil[] + p_recoil[-1]);
    double grad_f = (f[] - f[-1]) / Delta;
    // Signe '-' : la pression de recul s'oppose au flux et comprime la vapeur
    // Division par rho_mean (et non alpha.x) pour eviter l'ejection de la phase gazeuse
    av.x[] -= (pr_f / rho_mean) * grad_f;
  }
}
// 4. Evolution de la fraction volumique due au changement de phase
event end_timestep (i++) {
  foreach() {
    if (f[] > 1e-4 && f[] < 1.0 - 1e-4) {
      double delta_f = - (m_dot[] / rho1) * (dt / Delta);
      f[] = clamp (f[] + delta_f, 0.0, 1.0);
    }
  }
  boundary ({f});
}

event adapt (i++) {
  double uemax = 1e-2;
  adapt_wavelet ({f, u.x, u.y, T}, (double[]){0.01, uemax, uemax, 0.01}, LEVEL, 4);
}

// Export ParaView espace
event snapshot_vtu (t = 0; t += 0.5; t <= 25.0) {
  int step = (int) round(t / 0.5);
  char path[1100];
  snprintf (path, sizeof(path), "%s/bubble_%04d.vtu", outdir, step);
  FILE * fp = fopen (path, "w");
  if (fp) {
    output_vtu_ascii ((scalar *){f, T, p, m_dot, div_u}, (vector *){u}, fp);
    fclose (fp);
  }
}

// Diagnostics haute resolution temporelle
event logfile (i++; t <= 25.0) {
  double sb = 0.;
  double xb = 0., yb = 0.;
  double vbx = 0., vby = 0.;
  double t_bubble = 0.;
  double total_mdot = 0.;

  foreach(reduction(+:xb) reduction(+:yb) 
          reduction(+:vbx) reduction(+:vby) 
          reduction(+:sb) reduction(+:t_bubble)
          reduction(+:total_mdot)) {
    double dv = (1. - f[]) * dv();
    sb += dv;
    xb += x * dv;
    yb += y * dv;
    vbx += u.x[] * dv;
    vby += u.y[] * dv;
    t_bubble += T[] * dv;
    total_mdot += m_dot[] * Delta;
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
      if (mag > 0.) {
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

  fprintf (stderr, "t= %6.3f | Aire= %8.5e | V_rat= %6.3f | Pos_y= %8.5e | Vel_y= %8.5e | Re= %6.2f | Chi= %6.3f | T_b= %7.4f | mdot_tot= %8.5e | Nu= %6.3f\n",
           t, sb, V_ratio, yb, vby, Re, aspect_ratio, t_bubble, total_mdot, Nu_mean);
  fflush (stderr);

  if (t > 0.1 && V_ratio < 0.005) {
    fprintf (stderr, "Collapse total atteint a t = %6.3f\n", t);
    return 1;
  }
  if (yb > L0 - 2.0) {
    fprintf (stderr, "Bulle proche du plafond a t = %6.3f\n", t);
    return 1;
  }
}