/*
 * gcd_cpm_dump.h - optional raw dump of GCD/CPM electrode data.
 *
 * When enabled (mdrun option -cpmdump <prefix>) the charge-solve step writes,
 * for every electrode record, the induced charge and the electrode potential
 * to a self-describing binary file <prefix>.dump.  The file is meant to be
 * read by the offline analyzer g_gcd_electrode; the MD core only writes raw
 * data and performs no analysis.
 *
 * File layout (little-endian):
 *   header:  char    magic[8] = "GCDDUMP1"
 *            int32   nrec            number of electrode records
 *            int32   ncol            columns per record (2: charge, potential)
 *            int32   recid[nrec]     atom id of each record (UserElectrodeID)
 *            int32   grp[nrec]       polarity: +1 positive, -1 negative, 0 other
 *            float   pos[3*nrec]     electrode-site position (nm), record order
 *   records: int64   step
 *            double  time (ps)
 *            float   q[nrec]         induced charge (e), record order
 *            float   phi[nrec]       electrode potential (V), record order
 *
 * The header is written once (fresh run, or when the file is empty); a
 * continuation (step > 0) appends records only.
 */

#ifndef GCD_CPM_DUMP_H
#define GCD_CPM_DUMP_H

#include "typedefs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Output prefix set by the -cpmdump mdrun option; NULL or "" disables it. */
extern char *gcd_dump_file;

/* Output prefix for the (large, opt-in) bulk potential grid dump
 * (-cpmdumpgrid); NULL or "" disables it. */
extern char *gcd_griddump_file;

/* Dump intervals in MD steps (-cpmdumpnst / -cpmdumpgridnst).  0 or 1 means
 * "every charge solve"; a value N > 1 writes only when step % N == 0. */
extern int gcd_dump_nst;
extern int gcd_griddump_nst;

/* Append one record.  Opens/creates the file, writes the header when needed,
 * appends the record and closes the file.  Only the master rank should call
 * this.  nrec/recid/grp/pos are used for the header only (pos has 3*nrec
 * entries). */
void gcd_dump_write(const char *prefix, long long step, double time,
                    int nrec, const int *recid, const int *grp,
                    const real *pos, const real *q, const real *phi);

/* Append one potential-grid snapshot to <prefix>.grid (PME grid layout,
 * grid[(ix*pny+iy)*pnz+iz]).  Header: magic "GCDGRID1", pmegrid dims,
 * FFT dims (nkx/nky/nkz), offsets, order, box (9 doubles).
 * Record: step, time, float32 grid[pnx*pny*pnz].
 * Under DD every rank writes its own <prefix>.r<rank>.grid (rank-local grid)
 * with the offsets in the header, for the reader to stitch. */
void gcd_grid_dump_write(const char *prefix, long long step, double time,
                         int pnx, int pny, int pnz,
                         int nkx, int nky, int nkz,
                         int six, int siy, int siz, int order,
                         const double box[9], const real *grid);

#ifdef __cplusplus
}
#endif

#endif /* GCD_CPM_DUMP_H */
