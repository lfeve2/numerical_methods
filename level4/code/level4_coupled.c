/*
 * Level 4: two-phase bubble with a diffuse-interface Stefan source (Corrected).
 *
 * Key fixes applied:
 *   1. Interface normal & thermal gradient: n is guaranteed to point from vapour
 *      (f=0) to liquid (f=1) via grad(f), and the one-sided thermal gradient checks
 *      f_neighbor > f[] so it strictly samples the liquid side (giving mdot < 0 for
 *      condensation of a hot bubble in cold liquid).
 *   2. Recoil pressure: applied as an interfacial CSF-like force +P_rec * grad(f) / rho_avg,
 *      consistent with [p]_l^v = p_v - p_l > 0 and n pointing v -> l.
 *   3. VOF advection / phase change: removed double counting by subtracting the
 *      dilatation term f * div(u) = -f * stefanflow already applied by vof.h.
 *   4. Thermal stability: smooth tanh initial profile, minmod2 slope limiter on T,
 *      and TOLERANCE = 1e-4 to prevent multigrid stalls under nonzero div(u).
 */

#include "poisson.h"

scalar stefanflow[];   // projection produces div(u) = -stefanflow

/* Projection with the Stefan volume-change source. */
mgstats project_phasechange (face vector uf, scalar p,
                             face vector alpha,
                             double dt, int nrelax)
{
  scalar div[];
  foreach() {
    div[] = 0.;
    foreach_dimension()
      div[] += uf.x[1] - uf.x[];
    div[] /= dt*Delta;
    div[] += stefanflow[]/dt;
  }
  boundary ({div});
  mgstats mgp = poisson (p, div, alpha,
                         tolerance = TOLERANCE/sq(dt), nrelax = nrelax);
  foreach_face()
    uf.x[] -= dt*alpha.x[]*face_gradient_x (p, 0);
  boundary ((scalar *){uf});
  return mgp;
}

#define project project_phasechange
#include "navier-stokes/centered.h"
#undef project

#define mu(f) (1./(clamp(f,0,1)*(1./mu1 - 1./mu2) + 1./mu2))
#include "two-phase.h"
#include "tension.h"
#include "tracer.h"
#include "diffusion.h"

#ifndef BASE_OUTDIR
#define BASE_OUTDIR "output_level4"
#endif
#define RHOR 1000.
#define MUR  100.

/* Open top boundary: net volume flux is possible during phase change. */
u.n[top] = neumann(0.);
p[top]   = dirichlet(0.);
pf[top]  = dirichlet(0.);

scalar T[];
scalar * tracers = {T};
scalar mdot_field[];
scalar kappa_c[];
scalar recoil_pressure[];
scalar interface_pressure[];
scalar saturation_temperature[];
scalar un_liquid[];
scalar un_vapour[];
scalar kinetic_jump[];
scalar latent_factor[];

/* Dimensionless parameters. */
double Ga = 50.;
double Bo = 4.;
double Pr = 1.;
double Ja = 0.60;
double Cl = 0.02;
double Ec = 1.e-4; /* latent Eckert number: Ec = g*D/Lv */
int LEVEL = 11;    /* Default resolution (~21 cells/radius) */
double DT_MAX = 5e-5;
double PHASE_CFL = 0.1;
/* Runtime diagnostics for the Stefan and thermal solvers. */
double DT_PHASE_LAST = 0.;
double MAX_STEFANFLOW_LAST = 0.;
double THERMAL_RESB_LAST = 0.;
double THERMAL_RESA_LAST = 0.;
int THERMAL_ITER_LAST = 0;
bool THERMAL_STATS_VALID = false;
char casename[128] = "level4_reference";
char outdir[1024];

void output_vtu_ascii (scalar * list, vector * vlist, FILE * fp)
{
  int ncells = 0;
  foreach() ncells++;
  int npoints = 4*ncells;
  fprintf (fp, "<?xml version=\"1.0\"?>\n");
  fprintf (fp, "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
  fprintf (fp, "<UnstructuredGrid><Piece NumberOfPoints=\"%d\" NumberOfCells=\"%d\">\n", npoints, ncells);
  fprintf (fp, "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
  foreach() {
    double x0=x-Delta/2., x1=x+Delta/2., y0=y-Delta/2., y1=y+Delta/2.;
    fprintf(fp,"%g %g 0 %g %g 0 %g %g 0 %g %g 0\n",x0,y0,x1,y0,x1,y1,x0,y1);
  }
  fprintf(fp,"</DataArray></Points><Cells>\n");
  fprintf(fp,"<DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
  for(int j=0;j<ncells;j++) fprintf(fp,"%d %d %d %d\n",4*j,4*j+1,4*j+2,4*j+3);
  fprintf(fp,"</DataArray><DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
  for(int j=0;j<ncells;j++) fprintf(fp,"%d\n",4*(j+1));
  fprintf(fp,"</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
  for(int j=0;j<ncells;j++) fprintf(fp,"9\n");
  fprintf(fp,"</DataArray></Cells><CellData>\n");
  for (scalar s in list) {
    fprintf(fp,"<DataArray type=\"Float64\" Name=\"%s\" format=\"ascii\">\n",s.name);
    foreach() fprintf(fp,"%g\n",s[]);
    fprintf(fp,"</DataArray>\n");
  }
  for (vector v in vlist) {
    fprintf(fp,"<DataArray type=\"Float64\" Name=\"%s\" NumberOfComponents=\"3\" format=\"ascii\">\n",v.x.name);
    foreach() fprintf(fp,"%g %g 0\n",v.x[],v.y[]);
    fprintf(fp,"</DataArray>\n");
  }
  fprintf(fp,"</CellData></Piece></UnstructuredGrid></VTKFile>\n");
}

int main (int argc, char * argv[])
{
  if (argc > 1) LEVEL = atoi(argv[1]);
  if (argc > 2) Ga = atof(argv[2]);
  if (argc > 3) Bo = atof(argv[3]);
  if (argc > 4) Pr = atof(argv[4]);
  if (argc > 5) Ja = atof(argv[5]);
  if (argc > 6) Cl = atof(argv[6]);
  if (argc > 7) strncpy(casename, argv[7], sizeof(casename)-1);
  if (argc > 8) Ec = atof(argv[8]);
  casename[sizeof(casename)-1] = '\0';
  if (!(Ga > 0. && Bo > 0. && Pr > 0. && Ja >= 0. && Cl >= 0. && Ec >= 0.)) {
    fprintf(stderr, "Invalid parameters: require Ga, Bo, Pr > 0 and Ja, Cl, Ec >= 0\n");
    exit(EXIT_FAILURE);
  }
  fprintf(stderr, "Level 4 parameters: Ga=%g Bo=%g Pr=%g Ja=%g Cl=%g Ec=%g RHOR=%g MUR=%g LEVEL=%d\n",
          Ga, Bo, Pr, Ja, Cl, Ec, RHOR, MUR, LEVEL);

  const char * base = getenv("LEVEL4_OUTDIR");
  if (!base || !base[0]) base = BASE_OUTDIR;
  snprintf(outdir,sizeof(outdir),"%s/%s",base,casename);
  char cmd[1200];
  snprintf(cmd,sizeof(cmd),"mkdir -p \"%s\"",outdir);
  if (system(cmd) != 0) fprintf(stderr,"Warning: could not create output directory %s\n",outdir);

  size(48.);
  origin(-L0/2., -4.);
  init_grid(64);

  rho1 = 1.;
  rho2 = 1./RHOR;
  mu1 = 1./Ga;
  mu2 = 1./(MUR*Ga);
  f.sigma = 1./Bo;

  /* Prevent overshoots during scalar advection in divergent velocity fields */
  T.gradient = minmod2;

  DT = DT_MAX;
  TOLERANCE = 1e-4;
  NITERMAX = 500;

  run();
}

event init (t = 0)
{
  refine(sq(x)+sq(y-2.5)-sq(1.2) < 0 && level < LEVEL);
  fraction(f,sq(x)+sq(y-2.5)-sq(0.5));
  
  /*
   * Initial thermal field consistent with the interfacial Dirichlet value.
   * The previous tanh profile gave T=0.5 at r=R, while tracer_diffusion()
   * immediately imposed T_sat ~= 1 in mixed cells. That created an artificial
   * O(1) temperature jump at the first thermal solve.
   *
   * Here T=T_sat0 inside the bubble and at the interface, then decays into
   * the liquid over a few finest cells. The liquid-side gradient is therefore
   * present from t=0 and has the sign expected for condensation.
   */
  double delta_min = L0 / (1 << LEVEL);
  double ell_T = 4.0 * delta_min;
  double radius0 = 0.5;
  /* For this fraction/curvature convention, a circular bubble has kappa < 0. */
  double kappa0 = -1./radius0;
  double Tsat0 = 1. + Cl*(f.sigma*kappa0);
  foreach() {
    double r = sqrt(sq(x) + sq(y - 2.5));
    double d_liquid = max(0., r - radius0);
    T[] = max(1.e-8, Tsat0*exp(-d_liquid/ell_T));
    stefanflow[] = 0.;
    mdot_field[] = 0.;
    recoil_pressure[] = 0.;
    interface_pressure[] = 0.;
    saturation_temperature[] = 0.;
    un_liquid[] = 0.;
    un_vapour[] = 0.;
    kinetic_jump[] = 0.;
    latent_factor[] = 1.;
  }
  boundary({T,stefanflow,mdot_field,recoil_pressure,interface_pressure,
            saturation_temperature,un_liquid,un_vapour,kinetic_jump,latent_factor});
}

/* Compute interfacial Stefan flux and coupled jump closures */
void compute_phase_change (double * dt_phase_out)
{
  double alpha_l = 1./(Ga*Pr);
  curvature(f,kappa_c);
  double dt_phase = DT_MAX;
  double max_stefanflow = 0.;

  foreach(reduction(min:dt_phase) reduction(max:max_stefanflow)) {
    mdot_field[] = 0.;
    stefanflow[] = 0.;
    recoil_pressure[] = 0.;
    un_liquid[] = 0.;
    un_vapour[] = 0.;
    kinetic_jump[] = 0.;
    latent_factor[] = 1.;

    if (f[] > 1e-4 && f[] < 1. - 1e-4) {
      /* Guaranteed orientation: vapour (f=0) -> liquid (f=1) */
      coord n;
      n.x = (f[1,0] - f[-1,0])/(2.*Delta);
      n.y = (f[0,1] - f[0,-1])/(2.*Delta);
      double nn = sqrt(sq(n.x) + sq(n.y));

      if (nn > 1e-12) {
        n.x /= nn; n.y /= nn;

        /* One-sided liquid-side normal gradient using T_sat at cell center,
         * falling back to centered difference if neighbor is not strictly on liquid side.
         */
        int sx = (n.x >= 0.) ? 1 : -1;
        int sy = (n.y >= 0.) ? 1 : -1;
        double gx = (f[sx,0] > f[]) ? sx * (T[sx,0] - T[]) / Delta : (T[1,0] - T[-1,0])/(2.*Delta);
        double gy = (f[0,sy] > f[]) ? sy * (T[0,sy] - T[]) / Delta : (T[0,1] - T[0,-1])/(2.*Delta);
        double gradTn = gx*n.x + gy*n.y;

        double uGamma_n = u.x[]*n.x + u.y[]*n.y;

        double mdot = Ja*alpha_l*gradTn;
        for (int it = 0; it < 12; it++) {
          double uvn = uGamma_n - mdot/rho2;
          double uln = uGamma_n - mdot/rho1;
          double dK = 0.5*Ec*(sq(uvn) - sq(uln));
          double Leff = 1. + dK;
          if (!(Leff > 1e-10) || !isfinite(Leff)) {
            mdot = 0.;
            dK = 0.;
            Leff = 1.;
            break;
          }
          double mdot_new = (Ja*alpha_l*gradTn)/Leff;
          if (fabs(mdot_new-mdot) <= 1e-10*max(1.,fabs(mdot))) {
            mdot = mdot_new;
            break;
          }
          mdot = 0.5*mdot + 0.5*mdot_new;
        }

        double uvn = uGamma_n - mdot/rho2;
        double uln = uGamma_n - mdot/rho1;
        double dK = 0.5*Ec*(sq(uvn) - sq(uln));
        mdot_field[] = mdot;

        if (fabs(mdot) > 1e-14)
          dt_phase = min(dt_phase, PHASE_CFL*Delta*rho2/fabs(mdot));

        un_vapour[] = uvn;
        un_liquid[] = uln;
        kinetic_jump[] = dK;
        latent_factor[] = 1. + dK;

        /* div(u) = -stefanflow = mdot*(1/rho_v - 1/rho_l)/Delta */
        stefanflow[] = -mdot*(1./rho2 - 1./rho1)/Delta;
        max_stefanflow = max(max_stefanflow, fabs(stefanflow[]));
        if (fabs(stefanflow[]) > 1e-14)
          dt_phase = min(dt_phase, PHASE_CFL / fabs(stefanflow[]));

        /* Recoil pressure jump: [p]_l^v = p_v - p_l = mdot^2 * (1/rho_v - 1/rho_l) > 0 */
        recoil_pressure[] = sq(mdot)*(1./rho2 - 1./rho1);
      }
    }
  }
  boundary({mdot_field,stefanflow,recoil_pressure,kappa_c,un_liquid,
            un_vapour,kinetic_jump,latent_factor});
  *dt_phase_out = dt_phase;
  MAX_STEFANFLOW_LAST = max_stefanflow;
}

/* Compute phase change rates right before advection/projection in the step */
event stability (i++)
{
  double dt_phase = DT_MAX;
  compute_phase_change(&dt_phase);
  DT_PHASE_LAST = dt_phase;
  DT = min(DT_MAX, dt_phase);
}

/* Gravity and CSF-regularized recoil force.
 * Since [p]_l^v = p_v - p_l = P_rec > 0 and grad(f) points from vapour to liquid,
 * the pressure jump -grad(p) pushes the liquid in the +grad(f) direction:
 *   F_recoil = + P_rec * grad(f).
 */
event acceleration (i++)
{
  foreach_face(y)
    a.y[] -= 1.;

  foreach_face() {
    bool is_iface_left  = (f[-1] > 1e-4 && f[-1] < 1. - 1e-4);
    bool is_iface_right = (f[]   > 1e-4 && f[]   < 1. - 1e-4);
    if (is_iface_left || is_iface_right) {
      double prec_face = 0.;
      int count = 0;
      if (is_iface_left)  { prec_face += recoil_pressure[-1]; count++; }
      if (is_iface_right) { prec_face += recoil_pressure[];   count++; }
      prec_face /= count;

      double rho_avg = 0.5 * (rho1 + rho2);
      double grad_f = (f[] - f[-1]) / Delta;
      a.x[] += (prec_face * grad_f) / rho_avg;
    }
  }
}

/* Thermal diffusion and interfacial Dirichlet clamping */
event tracer_diffusion (i++)
{
  /* Compensate the -T*div(u) = +T*stefanflow compression introduced by conservative tracer.h */
  foreach()
    T[] -= dt * T[] * stefanflow[];
  boundary({T});

  face vector alpha_d[];
  double alpha = 1./(Ga*Pr);
  foreach_face()
    alpha_d.x[] = alpha;

  /* Two implicit half-steps are more robust than one full diffusion solve
   * for the initially steep thermal layer. tracer.h deliberately exposes
   * tracer_diffusion as an empty hook: this event is its intended overload.
   */
  mgstats mgT1 = diffusion(T, 0.5*dt, alpha_d);
  mgstats mgT2 = diffusion(T, 0.5*dt, alpha_d);
  THERMAL_ITER_LAST = max(mgT1.i, mgT2.i);
  THERMAL_RESB_LAST = max(mgT1.resb, mgT2.resb);
  THERMAL_RESA_LAST = max(mgT1.resa, mgT2.resa);
  THERMAL_STATS_VALID = true;

  foreach() {
    interface_pressure[] = 0.;
    saturation_temperature[] = 0.;
    if (f[] > 1e-4 && f[] < 1.-1e-4) {
      double kap = (kappa_c[] != nodata ? kappa_c[] : 0.);
      double p_ref = 0.;
      interface_pressure[] = p[] + f.sigma*kap;
      saturation_temperature[] = 1. + Cl*(interface_pressure[] - p_ref);
      T[] = saturation_temperature[];
    }
    /* Guard against tiny negative values from interpolation/round-off. */
    T[] = max(T[], 1.e-8);
  }
  boundary({T,interface_pressure,saturation_temperature});
}

/* Consistent VOF phase-change source. */
event phase_change_vof (i++,last)
{
  foreach() {
    if (f[] > 1e-4 && f[] < 1.-1e-4 && fabs(mdot_field[]) > 0.) {
      double target_rhs = -mdot_field[] / (rho1 * Delta);
      double vof_dilatation = f[] * (-stefanflow[]); // f * div(u) already applied by vof.h
      double df = dt * (target_rhs - vof_dilatation);
      f[] = clamp(f[] + df, 0., 1.);
    }
  }
  boundary({f});
}

event adapt (i++)
{
  adapt_wavelet({f,u.x,u.y,T,stefanflow},
                (double[]){0.005,0.01,0.01,0.005,0.05},LEVEL,4);
}

event snapshot_vtu (t = 0; t += 0.25; t <= 20.)
{
  int step = (int)round(t/0.25);
  char path[1200];
  snprintf(path,sizeof(path),"%s/bubble_%04d.vtu",outdir,step);
  FILE *fp=fopen(path,"w");
  if(fp) {
    output_vtu_ascii((scalar *){f,T,p,stefanflow,mdot_field,recoil_pressure,kappa_c,
                                  interface_pressure,saturation_temperature,un_liquid,
                                  un_vapour,kinetic_jump,latent_factor},(vector *){u},fp);
    fclose(fp);
  }
}

event logfile (i += 10; t <= 20.)
{
  double sb=0., xb=0., yb=0., vby=0., tb=0.;
  double mdot_sum=0., mdot_max=0., source_sum=0., interface_measure=0.;
  double kappa_sum=0.;
  double t_min=1.e30, t_max=-1.e30, u_max=0.;
  foreach(reduction(+:sb) reduction(+:xb) reduction(+:yb) reduction(+:vby)
          reduction(+:tb) reduction(+:mdot_sum) reduction(max:mdot_max)
          reduction(+:source_sum) reduction(+:interface_measure)
          reduction(+:kappa_sum) reduction(min:t_min) reduction(max:t_max)
          reduction(max:u_max)) {
    double dvol = (1. - f[])*dv();
    sb += dvol;
    xb += x*dvol;
    yb += y*dvol;
    vby += u.y[]*dvol;
    tb += T[]*dvol;
    t_min = min(t_min, T[]);
    t_max = max(t_max, T[]);
    u_max = max(u_max, sqrt(sq(u.x[]) + sq(u.y[])));
    mdot_sum += mdot_field[]*dv()/Delta;
    mdot_max = max(mdot_max,fabs(mdot_field[]));
    source_sum += stefanflow[]*dv();
    if (f[] > 1e-4 && f[] < 1.-1e-4) {
      interface_measure += dv()/Delta;
      kappa_sum += kappa_c[]*dv()/Delta;
    }
  }
  double inv=(sb > 1e-14 ? 1./sb : 0.);
  xb*=inv; yb*=inv; vby*=inv; tb*=inv;
  double rnorm = sqrt(max(sb,0.)/M_PI)/0.5;
  double vrat = sb/(M_PI*sq(0.5));
  double mdot_mean = interface_measure > 0. ? mdot_sum/interface_measure : 0.;
  double kappa_mean = interface_measure > 0. ? kappa_sum/interface_measure : 0.;
  double laplace_mean = kappa_mean/Bo;
  double Re = vby*Ga;
  fprintf(stderr,
    "t= %.6e | dt= %.6e | dt_phase= %.6e | R_norm= %.8e | V_rat= %.8e | Pos_y= %.8e | Vel_y= %.8e | Re= %.8e | T_b= %.8e | T_min= %.8e | T_max= %.8e | U_max= %.8e | mdot_mean= %.8e | mdot_max= %.8e | source_int= %.8e | max_stefanflow= %.8e | mgT_iter= %d | mgT_resb= %.3e | mgT_resa= %.3e | kappa_mean= %.8e | laplace_mean= %.8e | Ec= %.3e\n",
    t,dt,DT_PHASE_LAST,rnorm,vrat,yb,vby,Re,tb,t_min,t_max,u_max,
    mdot_mean,mdot_max,source_sum,MAX_STEFANFLOW_LAST,
    (THERMAL_STATS_VALID ? THERMAL_ITER_LAST : -1),
    (THERMAL_STATS_VALID ? THERMAL_RESB_LAST : -1.),
    (THERMAL_STATS_VALID ? THERMAL_RESA_LAST : -1.),
    kappa_mean,laplace_mean,Ec);
  fflush(stderr);
}
