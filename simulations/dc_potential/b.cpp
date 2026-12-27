// Surface charge of a biased wire in front of a grounded planar gate: a BEM approach
// (F. J. Garcia de Abajo, Huesca, 12-iii-2012; adapted by L. Prelat).  SI Sec. S6.
//
// Usage:   ./b.out eta N [nmax=10000]
//   eta  = D/a, distance from the wire AXIS to the gate in units of the radius a
//          (the SI uses the surface-to-gate gap d, so eta = 1 + d/a)
//   N    = number of boundary elements on half of the wire (mirror symmetry is used)
// Output:  one line per element: angle theta (degrees, -90..90) and the charge density n(theta)
//          (sin(theta) = -1 is the point facing the gate).  sigma/sigma0 = 4 n (see below).
//
// The image of the element at angle fip is its mirror image across the gate plane x = -eta,
// at (-sin(fip) - 2 eta, cos(fip)).  The solver reproduces the exact wire-plane solution
// (line charges at x = -eta +- sqrt(eta^2 - 1)) for any eta > 1.
//
// Normalization: the solver imposes (1/2pi) int dfi' n(fi') log(r_img^2/r^2) = 1, i.e. V0 = 1,
// so the surface charge is sigma = V0 n/(2 pi a) = 4 n sigma0 with sigma0 = V0/(8 pi a) (SI Sec. S6).
//
// Build:   g++ -O2 -o b.out b.cpp      (needs qfint.h, rmatrix.h, jga.h from this folder)

#include "qfint.h"
#include "rmatrix.h"

numero fi,eta;

numero Fint0(numero fip)
{
  numero ff=fi-fip; // theta_i - theta_j
  // log(|r_i - r_img(fip)|^2/|r_i - r(fip)|^2) for points r = (sin, cos) and the mirror image
  // r_img = (-sin(fip) - 2 eta, cos(fip)).  Since |r_i - r_img|^2 = 4 sin^2(ff/2) + 4 (eta + sin fi)(eta + sin fip),
  // this is the kernel of SI Sec. S6, with eta = 1 + d/a:
  return log(1.0 + (eta + sin(fi)) * (eta + sin(fip)) / sqr(sin(ff/2)));
}

numero Fint(numero fip) {return Fint0(fip)+Fint0(pi-fip);}

int main(int argc, char **argv)
{
  if(argc<3) on_syntax_error("b.cpp", "b.out eta N [nmax=10000]");
  eta=atof(argv[1]);
  int N=atoi(argv[2]);
  int nmax=10000;  if(argc>3) nmax=atoi(argv[3]);
  int i,j;  numero dfi=pi/N,val,nfi;  rmatrix M(N,N); // dfi: angular size of an element

  for(i=0; i<N; i++)
  for(j=0; j<N; j++) {
    fi=(i+0.5)*dfi-pi/2;
    if(i!=j) val=qfint(j*dfi-pi/2,(j+1)*dfi-pi/2,Fint,1e-12,nmax);  // off-diagonal elements
    else     val=qfint(j*dfi-pi/2,fi,Fint,1e-12,nmax)               // diagonal: split the
                +qfint(fi,(j+1)*dfi-pi/2,Fint,1e-12,nmax);          // integral at the singularity
    M.a(i,j,val);
  }

  --M; // matrix inversion

  for(i=0; i<N; i++) {     // charge density of element i: 2 pi sum_j (M^-1)_ij
    val=0;  for(j=0; j<N; j++) val+=M.a(i,j);  nfi=2*pi*val;
    printf("%g %g\n", ((i+0.5)*dfi-pi/2)*180/pi, nfi);
  }

  return 0;
}
