#include "pme_internalDataStructure.h"
#include "gcd_cpm.h"

/*
 * [config] GCD/CPM file names.
 * The defaults reproduce the original hard-coded names. They can be
 * overridden from the mdrun command line with:
 *   -cpmcontrol <file>   itpgcd.bin
 *   -cpmmatrix  <file>   inv_MatrixA_cc.bin
 *   -cpmmatrix2 <file>   MatrixA.bin (only used by the rerun helper)
 *   -cpmvoltage <file>   BulkOUT.dat
 *   -cpmcharge  <file>   out_charge.txt
 *   -cpmrestart <file>   gcd_cpm_restart.dat
 * The values are set once in mdrun's main() before the MD loop starts.
 */
char *gcd_control_file = "itpgcd.bin";
char *gcd_matrix_file  = "inv_MatrixA_cc.bin";
char *gcd_matrix2_file = "MatrixA.bin";
char *gcd_voltage_file = "BulkOUT.dat";
char *gcd_charge_file  = "out_charge.txt";
char *gcd_restart_file = "gcd_cpm_restart.dat";

/*
 * [restart] Current global MD step, updated by force.c at the start of every
 * force call so that the CPM code in pme.c (which has no step argument) can
 * stamp/validate the restart file.
 */
GMX_GCD_THREAD_LOCAL gmx_large_int_t gcd_current_step = 0;

/*
 * [GCD] Constant-current mode state.
 *   gcd_constant_current : 1 when CPMVoltageMode is negative (GCD), else 0.
 *                          Set once in pme.c when itpgcd.bin is read.
 *   gcd_nowQset          : target electrode charge for the current solve step,
 *                          evaluated from the shared waveform in pme.c.
 * Both are per-rank (thread-local) like the rest of the GCD state.
 */
GMX_GCD_THREAD_LOCAL int  gcd_constant_current = 0;
GMX_GCD_THREAD_LOCAL real gcd_nowQset = 0.0;
/* [GCD] Applied current (dQ/dt, in e/ps) for the current charge-solve step, and
 * the MD time step (ps), used to form the finite difference. */
GMX_GCD_THREAD_LOCAL real gcd_nowIset = 0.0;
GMX_GCD_THREAD_LOCAL real gcd_dt = 0.0;

/*
 * [parallel] Electrode-index <-> atom-index mapping.
 *
 * The electrode sites (records) are indexed 0..NUserSelectGrid-1, while their
 * corresponding global atom indices are given by UserElectrodeID[j]. These are
 * NOT necessarily equal, so every place that mixes the two must go through
 * this map:
 *   g_atom2rec[g] = record index j if global atom g is electrode record j,
 *                   or -1 otherwise.
 *   g_rec2atom[j] = global atom index of electrode record j.
 * The map is built once (from itpgcd.bin) and is identical on every rank.
 */
static GMX_GCD_THREAD_LOCAL int *g_atom2rec  = NULL;
static GMX_GCD_THREAD_LOCAL int *g_rec2atom  = NULL;
static GMX_GCD_THREAD_LOCAL int  g_gcd_nrec  = 0;
static GMX_GCD_THREAD_LOCAL int  g_gcd_nall  = 0;

void gcd_build_atom_map(const int *userElectrodeID, int nrec, int nallatoms)
{
	int i;
	if (g_atom2rec == NULL)
	{
		snew(g_atom2rec, nallatoms);
	}
	if (g_rec2atom == NULL)
	{
		snew(g_rec2atom, nrec);
	}
	for (i = 0; i < nallatoms; i++)
	{
		g_atom2rec[i] = -1;
	}
	for (i = 0; i < nrec; i++)
	{
		g_rec2atom[i]   = userElectrodeID[i];
		g_atom2rec[userElectrodeID[i]] = i;
	}
	g_gcd_nrec = nrec;
	g_gcd_nall = nallatoms;
}

int gcd_is_electrode_atom(int g)
{
	return (g >= 0 && g < g_gcd_nall && g_atom2rec != NULL && g_atom2rec[g] >= 0);
}

int gcd_record_of_atom(int g)
{
	return (g >= 0 && g < g_gcd_nall && g_atom2rec != NULL) ? g_atom2rec[g] : -1;
}

int gcd_atom_of_record(int j)
{
	return (j >= 0 && j < g_gcd_nrec && g_rec2atom != NULL) ? g_rec2atom[j] : -1;
}


/*
 * gcd_cpm.c - constant-potential method (CPM) for electrochemical electrodes.
 *
 * The electrode atoms are the first NUserSelectGrid global atom indices.
 * Their charges are NOT fixed: at every electrode-charge update step they are
 * solved such that the electrostatic potential at each electrode site matches
 * the potential prescribed by the user (UserSetPot / UserSetCurvePot).
 *
 * One charge-update step consists of:
 *   1. getPhiOfElectrode()
 *        Evaluate the potential at every electrode site as the sum of
 *          - a short-range real-space part from the bulk charges,
 *          - the reciprocal-space part interpolated from the PME grid,
 *          - an optional constant external field (3DC) part.
 *        The difference between the prescribed potential and this value is the
 *        "external" driving potential used in the next step.
 *   2. getChargeOfElectrode()
 *        Solve the linear system  Q = A^-1 * V_extern  with the pre-computed
 *        inverse electrode-interaction matrix A^-1, yielding the induced
 *        electrode charges Q.
 *   3. force_callz()
 *        Add the electrode-bulk real-space forces that correspond to the same
 *        short-range potential used in step 1.
 *
 * getPhiOfBulk() reports the average potential in a bulk slab, and
 * getPhiOfElectrodeRerun() reconstructs electrode potentials from a stored
 * charge trajectory (rerun).
 *
 * The constants potUnit and evscale (defined in pme_internalDataStructure.h)
 * convert between GROMACS potential/charge units and the units used by the
 * pre-computed electrode matrices.
 */



int pbc_int(int i, int N)
{
	/* Wrap an integer index i into the periodic range [0, N). */
	if (i >= N)
		i -= N;
	else if (i < 0)
		i += N;
	return i;
}

/* Allocation helpers. They use fftw_malloc so that the buffers are also
 * suitable for FFTW-based code.
 */
real ***CreateCubic_pme(int rows, int cols, int lays)
{
	int i, j;
	real ***m;
	m = (real ***)fftw_malloc(sizeof(real **) * rows);
	for (i = 0; i < rows; i++)
	{
		m[i] = (real **)fftw_malloc(sizeof(real *) * cols);
		for (j = 0; j < cols; j++)
			m[i][j] = (real *)fftw_malloc(sizeof(real) * lays);
	}
	return m;
}

real *CreateCubic2(int rows, int cols, int lays)
{
	real *m;
	m = (real *)fftw_malloc(sizeof(real) * rows * cols * lays);
	return m;
}

real *CreateMatrix2(int rows, int cols)
{
	real *m;
	m = (real *)fftw_malloc(sizeof(real) * rows * cols);
	return m;
}

real *CreateVector2(int rows)
{
	real *m;
	m = (real *)fftw_malloc(sizeof(real) * rows);
	return m;
}

double *CreateVector2Double(int rows)
{
	double *m;
	m = (double *)fftw_malloc(sizeof(double) * rows);
	return m;
}

float *CreateVector2Float(int rows)
{
	float *m;
	m = (float *)fftw_malloc(sizeof(float) * rows);
	return m;
}

int *CreateVector2Int(int rows)
{
	int *m;
	m = (int *)fftw_malloc(sizeof(int) * rows);
	return m;
}




/* getPhiKOfElectrode
 * Interpolate the reciprocal-space potential at one electrode site from the
 * real-space PME potential grid.
 *   grid   : local PME potential grid (already inverse-transformed to real space)
 *   atc    : atom communication data holding the B-spline coefficients (theta)
 *            and the base grid index (idx) of the electrode sites
 *   atomID : index of the electrode site in atc (0..NUserSelectGrid-1)
 * Returns the potential obtained by summing grid * B-spline weights over the
 * pme_order^3 stencil around the site.
 */
real getPhiKOfElectrode(gmx_pme_t pme, real *grid,
						pme_atomcomm_t *atc, int atomID)
{
	splinedata_t *spline;
	int n, ithx, ithy, ithz, i0, j0, k0;
	int index_x, index_xy;
	int *idxptr;
	real pot, tx, ty, qn, gval;
	real *thx, *thy, *thz;
	int norder;
	int order;

	spline = &atc->spline[0];
	//printf("spline->n=%d\n",spline->n);

	order = pme->pme_order;

	n = atomID;
	qn = atc->q[n];

	//printf("qn = %f \n",qn);

	idxptr = atc->idx[n];
	norder = n * order;

	i0 = idxptr[XX];
	j0 = idxptr[YY];
	k0 = idxptr[ZZ];
	//printf("i0=%d,j0=%d,k0=%d\n",i0,j0,k0);
	/* Pointer arithmetic alert, next three statements */
	thx = spline->theta[XX] + norder;
	thy = spline->theta[YY] + norder;
	thz = spline->theta[ZZ] + norder;

	pot = 0;
	for (ithx = 0; (ithx < order); ithx++)
	{
		index_x = (i0 + ithx) * pme->pmegrid_ny * pme->pmegrid_nz;
		tx = thx[ithx];

		for (ithy = 0; (ithy < order); ithy++)
		{
			index_xy = index_x + (j0 + ithy) * pme->pmegrid_nz;
			ty = thy[ithy];

			for (ithz = 0; (ithz < order); ithz++)
			{
				gval = grid[index_xy + (k0 + ithz)];
				//printf("tx=%f,ty=%f,tz=%f,=%f\n",tx,ty,thz[ithz],gval);
				pot += tx * ty * thz[ithz] * gval;
			}
		}
	}

	return pot;
}

/* getPhiKOfElectrodeFull
 * [parallel] Variant of getPhiKOfElectrode for the case where the complete
 * potential grid has been gathered onto every rank (see pme.c). The electrode
 * site indices in atc->idx are global grid indices (built with an identity
 * global-to-local mapping), so the stencil is wrapped periodically over the
 * full nkx x nky x nkz grid.
 */
real getPhiKOfElectrodeFull(gmx_pme_t pme, real *fullgrid,
							pme_atomcomm_t *atc, int atomID)
{
	splinedata_t *spline;
	int n, ithx, ithy, ithz, i0, j0, k0, ix, iy, iz;
	int *idxptr;
	real pot, tx, ty, gval;
	real *thx, *thy, *thz;
	int norder, order;
	int nkx, nky, nkz;

	spline = &atc->spline[0];
	order  = pme->pme_order;
	nkx    = pme->nkx;
	nky    = pme->nky;
	nkz    = pme->nkz;

	n      = atomID;
	idxptr = atc->idx[n];
	norder = n * order;

	i0 = idxptr[XX];
	j0 = idxptr[YY];
	k0 = idxptr[ZZ];

	thx = spline->theta[XX] + norder;
	thy = spline->theta[YY] + norder;
	thz = spline->theta[ZZ] + norder;

	pot = 0;
	for (ithx = 0; (ithx < order); ithx++)
	{
		ix = (i0 + ithx) % nkx;
		tx = thx[ithx];

		for (ithy = 0; (ithy < order); ithy++)
		{
			iy = (j0 + ithy) % nky;
			ty = thy[ithy];

			for (ithz = 0; (ithz < order); ithz++)
			{
				iz   = (k0 + ithz) % nkz;
				gval = fullgrid[(ix * nky + iy) * nkz + iz];
				pot += tx * ty * thz[ithz] * gval;
			}
		}
	}

	return pot;
}

/* getPhiOfElectrode
 * Compute the electrostatic potential at every electrode site and convert it
 * into the "external" driving potential used by getChargeOfElectrode().
 *
 * The site potential is assembled from three parts:
 *   PotReal : short-range real-space contribution of the bulk charges. The
 *             kernel erfc(alpha*r)/r - erfc(eta*r)/r is short-ranged (the
 *             second term cancels the long-range tail that PME already
 *             provides), so only bulk atoms closer than rcutoff contribute.
 *   PotRec  : reciprocal-space contribution interpolated from the PME grid
 *             (see getPhiKOfElectrode).
 *   Pot3dc  : optional contribution of a constant external electric field,
 *             used with the 3DC Ewald geometry.
 *
 * externElectrodePot[i] = UserSetPot[i] - (PotReal+PotRec+Pot3dc)*potUnit
 * is the potential difference that drives the induced electrode charge and is
 * passed to getChargeOfElectrode(). externElectrodeReal / externElectrodeRec
 * return the separate real- and reciprocal-space parts for diagnostics.
 *
 * atc          : bulk atoms (positions/charges) for the real-space sum
 * atcForSpline : electrode-site spline data for the reciprocal interpolation
 */
void getPhiOfElectrode(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, pme_atomcomm_t *atcForSpline, real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
					   real *UserSelectPosition, real *UserSetPot, real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec)
{
	/* Cached geometry.
	 * [parallel] Thread-local per-rank state; original shared declarations:
	 *   static int natoms, order;
	 *   static int nx, ny, nz, pnx, pny, pnz;
	 *   static real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ, eta, rlist;
	 *   static int bFirst = 1;
	 */
	static GMX_GCD_THREAD_LOCAL int natoms, order;
	static GMX_GCD_THREAD_LOCAL int nx, ny, nz, pnx, pny, pnz;
	static GMX_GCD_THREAD_LOCAL real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ, eta, rlist;
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;

	int i, j, i0, j0, k0, pmeidx;
	int *idxptr;
	real qn, xnX, xnY, xnZ, deltaX, deltaY, deltaZ, rij;
	/* Per-site potential buffers; [parallel] thread-local per-rank
	 * (original: static real *PotRec, *PotReal, *Pot3dc, *PotRealTemp;)
	 */
	static GMX_GCD_THREAD_LOCAL real *PotRec, *PotReal, *Pot3dc, *PotRealTemp;

	if (bFirst)
	{
		//printf("g_ewald = %f\n",ewaldcoeff);
		order = pme->pme_order;
		natoms = atc->n;
		nx = pme->nkx;
		ny = pme->nky;
		nz = pme->nkz;
		pnx = pme->pmegrid_nx;
		pny = pme->pmegrid_ny;
		pnz = pme->pmegrid_nz;
		spacing_x = box[XX][XX] / nx;
		spacing_y = box[YY][YY] / ny;
		spacing_z = box[ZZ][ZZ] / nz;
		boxX = box[XX][XX];
		boxY = box[YY][YY];
		boxZ = box[ZZ][ZZ];
		eta = 19.79;
		rlist = rcutoff * 1.2;
		PotRec = CreateVector2(NUserSelectGrid);
		PotReal = CreateVector2(NUserSelectGrid);
		Pot3dc = CreateVector2(NUserSelectGrid);
		PotRealTemp = CreateVector2(  NUserSelectGrid);
		bFirst = 0;
	}

	for (i = 0; i <   NUserSelectGrid; i++)
	{
		PotRealTemp[i] = 0.0;
	}

	for (i = 0; i < NUserSelectGrid; i++)
	{
		PotReal[i] = 0.0;
		PotRec[i] = 0.0;
	}

	int Nj;
	/* Real-space part PotReal:
	 * sum the short-range kernel
	 *   ONE_4PI_EPS0/eps_r * q_i * ( erfc(alpha*r)/r - erfc(eta*r)/r )
	 * over all bulk atoms i for every electrode site j. Minimum-image
	 * distances are used. Nj counts the neighbours within rlist and is kept
	 * for diagnostics only.
	 * [parallel] Electrode atoms are identified through gcd_is_electrode_atom()
	 * because the electrode-record index is not the atom index.
	 */
	for (i = 0; i < natoms; i++)
	{
		if (gcd_is_electrode_atom(i))
		{
			continue;
		}
		qn = atc->q[i];
		xnX = atc->x[i][XX];
		xnY = atc->x[i][YY];
		xnZ = atc->x[i][ZZ];

		if ((qn != 0))
		{
			Nj = 0;
			for (j = 0; j < NUserSelectGrid; j++)
			{
				deltaX = fabsf(xnX - UserSelectPosition[3 * j]);
				if (deltaX > (boxX / 2))
				{
					deltaX = boxX - deltaX;
				}
				deltaY = fabsf(xnY - UserSelectPosition[3 * j + 1]);
				if (deltaY > (boxY / 2))
				{
					deltaY = boxY - deltaY;
				}
				deltaZ = fabsf(xnZ - UserSelectPosition[3 * j + 2]);
				/* 3D periodic boundary conditionn */
				if (deltaZ > (boxZ / 2))
				{
					deltaZ = boxZ - deltaZ;
				}
				if (deltaX < rlist && deltaY < rlist && deltaZ < rlist)
				{
					rij = sqrt(deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ);
					if (rij < rlist)
					{
						Nj++;
					}
					if (rij < rcutoff)
					{
						PotRealTemp[j] += ONE_4PI_EPS0 / pme->epsilon_r * qn * (erfc(ewaldcoeff * rij) / rij - erfc(eta * rij) / rij);
					}
				}
			}
		}
	}


	/* Reciprocal-space part PotRec: interpolate the PME potential grid at each
	 * electrode site using its pre-computed B-spline coefficients.
	 */
	for (i = 0; i < NUserSelectGrid; i++)
	{
		PotRec[i] = getPhiKOfElectrode(pme, grid, atcForSpline, i);
		/* debug */
		if (0)
		{
			printf("i=%d,potrec=%f\n", i, potUnit * PotRec[i]);
		}
	}

	/* Optional 3DC part Pot3dc: linear potential of a constant external field
	 * along z, referenced to the box centre. Only used with the 3DC geometry.
	 */
	if (ThreedOrThreedc == 1)
	{
		for (i = 0; i < NUserSelectGrid; i++)
		{
			Pot3dc[i] = (UserSelectPosition[3 * i + 2] - boxZ / 2) * ElectricField;
			//printf("Pot3dc[%d]=%f\n",i,Pot3dc[i]);
		}
	}

	/* Combine the three contributions and form the external driving potential
	 *   externElectrodePot = UserSetPot - (PotReal + PotRec + Pot3dc)*potUnit
	 * The real- and reciprocal-space parts are also stored separately.
	 */
	for (i = 0; i < NUserSelectGrid; i++)
	{
			PotReal[i] += PotRealTemp[ i];
			//printf("PotRealTemp[%d*2+%d]=%f",j,i,PotRealTemp[j*NUserSelectGrid+i]);
		if (ThreedOrThreedc == 1)
		{
			externElectrodePot[i] = UserSetPot[i]-(PotReal[i]+PotRec[i]+Pot3dc[i])*potUnit;
			// printf("UserSetPot[%d]=%f, PotReal[%d]=%f, PotRec[%d]=%f, Pot3dc[%d]=%f, externElectrodePot[%d]=%f\n", i, UserSetPot[i], i, PotReal[i], i, PotRec[i], i, Pot3dc[i], i, externElectrodePot[i]);
			// externElectrodePot[i] = -(PotReal[i] + PotRec[i] + Pot3dc[i]) * potUnit;
			externElectrodeReal[i] = PotReal[i];
			externElectrodeRec[i] = PotRec[i] + Pot3dc[i];
		}
		else
		{
			externElectrodePot[i] = UserSetPot[i]-(PotReal[i]+PotRec[i])*potUnit;
			// printf("UserSetPot[%d]=%f, PotReal[%d]=%f, PotRec[%d]=%f, externElectrodePot[%d]=%f\n", i, UserSetPot[i], i, PotReal[i], i, PotRec[i], i, externElectrodePot[i]);
			// externElectrodePot[i] = -(PotReal[i] + PotRec[i]) * potUnit; // constant current
			externElectrodeReal[i] = PotReal[i];
			externElectrodeRec[i] = PotRec[i];
		}
		/* debug */
		// if (0)
		// {
			
			// printf("x=%f, y=%f, z=%f, potreal=%f, potrec=%f, pot3dc=%f, ElectrodePot=%f\n", UserSelectPosition[3 * i], UserSelectPosition[3 * i + 1], UserSelectPosition[3 * i + 2], potUnit * PotReal[i], potUnit * PotRec[i], potUnit * Pot3dc[i], externElectrodePot[i]);

			// printf("x=%f, y=%f, z=%f, potreal=%f, potrec=%f, pot3dc=%f, ElectrodePot=%f\n", UserSelectPosition[3 * i], UserSelectPosition[3 * i + 1], UserSelectPosition[3 * i + 2], PotReal[i], PotRec[i], Pot3dc[i], externElectrodePot[i]);

		// }
	}
}

/* getPhiKOfElectrodeDist
 * [parallel] Distributed variant of getPhiKOfElectrode. Instead of the
 * complete grid it uses only this rank's local pmegrid core: for every
 * B-spline stencil point whose global grid index falls inside
 * [start, start+ndata) the local grid value is accumulated. Summing the
 * per-rank partial results across ranks (gmx_sum) yields the full
 * interpolation without gathering the whole grid.
 *
 * atc must hold the electrode-site splines built with a global (identity)
 * grid index map, so that atc->idx holds global base grid indices.
 */
real getPhiKOfElectrodeDist(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, int atomID,
							const int *ndata, const int *start)
{
	splinedata_t *spline;
	int n, ithx, ithy, ithz, i0, j0, k0, gx, gy, gz, lx, ly, lz;
	int *idxptr;
	real pot, tx, ty, gval;
	real *thx, *thy, *thz;
	int norder, order;
	int nkx, nky, nkz, pny, pnz;

	spline = &atc->spline[0];
	order  = pme->pme_order;
	nkx    = pme->nkx;
	nky    = pme->nky;
	nkz    = pme->nkz;
	pny    = pme->pmegrid_ny;
	pnz    = pme->pmegrid_nz;

	n      = atomID;
	idxptr = atc->idx[n];
	norder = n * order;

	i0 = idxptr[XX];
	j0 = idxptr[YY];
	k0 = idxptr[ZZ];

	thx = spline->theta[XX] + norder;
	thy = spline->theta[YY] + norder;
	thz = spline->theta[ZZ] + norder;

	pot = 0;
	for (ithx = 0; ithx < order; ithx++)
	{
		gx = (i0 + ithx) % nkx;
		if (gx < start[XX] || gx >= start[XX] + ndata[XX])
		{
			continue;
		}
		lx = gx - start[XX];
		tx = thx[ithx];

		for (ithy = 0; ithy < order; ithy++)
		{
			gy = (j0 + ithy) % nky;
			if (gy < start[YY] || gy >= start[YY] + ndata[YY])
			{
				continue;
			}
			ly = gy - start[YY];
			ty = thy[ithy];

			for (ithz = 0; ithz < order; ithz++)
			{
				gz = (k0 + ithz) % nkz;
				if (gz < start[ZZ] || gz >= start[ZZ] + ndata[ZZ])
				{
					continue;
				}
				lz   = gz - start[ZZ];
				gval = grid[(lx * pny + ly) * pnz + lz];
				pot += tx * ty * thz[ithz] * gval;
			}
		}
	}

	return pot;
}

/* getPhiOfElectrodeDD
 * [parallel] Multi-rank (domain-decomposed) variant of getPhiOfElectrode.
 *
 * The real-space part PotReal is summed only over this rank's home bulk atoms
 * (electrode atoms excluded through the index map) and then reduced over all
 * ranks with gmx_sum. The reciprocal part PotRec is computed by a distributed
 * interpolation over the local pmegrid core (getPhiKOfElectrodeDist) and then
 * reduced. The final assembly is identical to getPhiOfElectrode.
 *
 * grid      : this rank's local PME potential grid (pmegrid)
 * ndata/start: local core size and global start of the pmegrid
 * xpp/qpp   : this rank's home coordinates/charges (index 0..homenr-1)
 * gatindex  : global atom index of each local atom (cr->dd->gatindex)
 */
void getPhiOfElectrodeDD(gmx_pme_t pme, real *grid, const int *ndata, const int *start,
						 rvec *xpp, real *qpp, int homenr, int *gatindex,
						 pme_atomcomm_t *atcForSpline,
						 real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
						 real *UserSelectPosition, real *UserSetPot,
						 real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec,
						 t_commrec *cr)
{
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;
	static GMX_GCD_THREAD_LOCAL real boxX, boxY, boxZ, eta, rlist;
	static GMX_GCD_THREAD_LOCAL real *PotRec, *PotReal, *Pot3dc, *PotRealTemp;
	int i, j, g;
	real qn, xnX, xnY, xnZ, deltaX, deltaY, deltaZ, rij;

	if (bFirst)
	{
		boxX  = box[XX][XX];
		boxY  = box[YY][YY];
		boxZ  = box[ZZ][ZZ];
		eta   = 19.79;
		rlist = rcutoff * 1.2;
		PotRec      = CreateVector2(NUserSelectGrid);
		PotReal     = CreateVector2(NUserSelectGrid);
		Pot3dc      = CreateVector2(NUserSelectGrid);
		PotRealTemp = CreateVector2(NUserSelectGrid);
		bFirst = 0;
	}

	for (i = 0; i < NUserSelectGrid; i++)
	{
		PotRealTemp[i] = 0.0;
		PotReal[i]     = 0.0;
		PotRec[i]      = 0.0;
	}

	/* Real-space part: only this rank's home bulk atoms contribute. */
	for (i = 0; i < homenr; i++)
	{
		g = gatindex[i];
		if (gcd_is_electrode_atom(g))
		{
			continue;
		}
		qn  = qpp[i];
		xnX = xpp[i][XX];
		xnY = xpp[i][YY];
		xnZ = xpp[i][ZZ];

		if (qn == 0)
		{
			continue;
		}
		for (j = 0; j < NUserSelectGrid; j++)
		{
			deltaX = fabsf(xnX - UserSelectPosition[3 * j]);
			if (deltaX > (boxX / 2))
			{
				deltaX = boxX - deltaX;
			}
			deltaY = fabsf(xnY - UserSelectPosition[3 * j + 1]);
			if (deltaY > (boxY / 2))
			{
				deltaY = boxY - deltaY;
			}
			deltaZ = fabsf(xnZ - UserSelectPosition[3 * j + 2]);
			if (deltaZ > (boxZ / 2))
			{
				deltaZ = boxZ - deltaZ;
			}
			if (deltaX < rlist && deltaY < rlist && deltaZ < rlist)
			{
				rij = sqrt(deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ);
				if (rij < rcutoff)
				{
					PotRealTemp[j] += ONE_4PI_EPS0 / pme->epsilon_r * qn * (erfc(ewaldcoeff * rij) / rij - erfc(eta * rij) / rij);
				}
			}
		}
	}
	/* Reduce the per-rank partial sums into the global real-space potential. */
	gmx_sum(NUserSelectGrid, PotRealTemp, cr);

	/* Reciprocal part: distributed interpolation over the local pmegrid core,
	 * then reduce the per-rank partial sums. */
	for (i = 0; i < NUserSelectGrid; i++)
	{
		PotRec[i] = getPhiKOfElectrodeDist(pme, grid, atcForSpline, i, ndata, start);
	}
	gmx_sum(NUserSelectGrid, PotRec, cr);

	/* Optional 3DC part. */
	if (ThreedOrThreedc == 1)
	{
		for (i = 0; i < NUserSelectGrid; i++)
		{
			Pot3dc[i] = (UserSelectPosition[3 * i + 2] - boxZ / 2) * ElectricField;
		}
	}

	for (i = 0; i < NUserSelectGrid; i++)
	{
		PotReal[i] += PotRealTemp[i];
		if (ThreedOrThreedc == 1)
		{
			externElectrodePot[i]  = UserSetPot[i] - (PotReal[i] + PotRec[i] + Pot3dc[i]) * potUnit;
			externElectrodeReal[i] = PotReal[i];
			externElectrodeRec[i]  = PotRec[i] + Pot3dc[i];
		}
		else
		{
			externElectrodePot[i]  = UserSetPot[i] - (PotReal[i] + PotRec[i]) * potUnit;
			externElectrodeReal[i] = PotReal[i];
			externElectrodeRec[i]  = PotRec[i];
		}
	}
}

/* force_callzDD
 * [parallel] Multi-rank variant of force_callz. Only this rank's home bulk
 * atoms receive the electrode-bulk real-space force; the electrode positions
 * and charges are global and identical on every rank. The force is written
 * directly into the local force array fpp (index 0..homenr-1).
 */
void force_callzDD(gmx_pme_t pme, rvec *xpp, rvec *fpp, real *qpp, int homenr, int *gatindex,
				   real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
				   real *UserSelectPosition, real *Qglob)
{
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;
	static GMX_GCD_THREAD_LOCAL real boxX, boxY, boxZ, alpha, alpha2, eta, eta2, rcutoff2, sqrtM_PI;
	int i, j, g;
	real qn, qelectrode, xnX, xnY, xnZ, deltaX, deltaY, deltaZ, rij, rij2, rij3, fij_r;

	if (bFirst)
	{
		boxX      = box[XX][XX];
		boxY      = box[YY][YY];
		boxZ      = box[ZZ][ZZ];
		alpha     = ewaldcoeff;
		alpha2    = alpha * alpha;
		eta       = 19.79;
		eta2      = eta * eta;
		rcutoff2  = rcutoff * rcutoff;
		sqrtM_PI  = sqrt(M_PI);
		bFirst = 0;
	}

	for (i = 0; i < homenr; i++)
	{
		g = gatindex[i];
		if (gcd_is_electrode_atom(g))
		{
			continue;
		}
		qn  = qpp[i];
		xnX = xpp[i][XX];
		xnY = xpp[i][YY];
		xnZ = xpp[i][ZZ];

		if (qn == 0)
		{
			continue;
		}
		for (j = 0; j < NUserSelectGrid; j++)
		{
			qelectrode = Qglob[j];
			deltaX = xnX - UserSelectPosition[3 * j];
			if (fabsf(deltaX) > (boxX / 2))
			{
				if (deltaX < 0)
					deltaX = boxX + deltaX;
				else
					deltaX = -boxX + deltaX;
			}
			deltaY = xnY - UserSelectPosition[3 * j + 1];
			if (fabsf(deltaY) > (boxY / 2))
			{
				if (deltaY < 0)
					deltaY = boxY + deltaY;
				else
					deltaY = -boxY + deltaY;
			}
			deltaZ = xnZ - UserSelectPosition[3 * j + 2];
			if (fabsf(deltaZ) > (boxZ / 2))
			{
				if (deltaZ < 0)
					deltaZ = boxZ + deltaZ;
				else
					deltaZ = -boxZ + deltaZ;
			}

			if (fabsf(deltaX) < rcutoff && fabsf(deltaY) < rcutoff && fabsf(deltaZ) < rcutoff)
			{
				rij2 = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ;
				if (rij2 < rcutoff2)
				{
					rij   = sqrt(rij2);
					rij3  = rij * rij2;
					fij_r = 2 * alpha * exp(-alpha2 * rij2) / (sqrtM_PI * rij2) + erfc(alpha * rij) / (rij3)
						- (2 * eta * exp(-eta2 * rij2) / (sqrtM_PI * rij2) + erfc(eta * rij) / (rij3));
					fij_r = ONE_4PI_EPS0 / pme->epsilon_r * qn * qelectrode * fij_r;
					fpp[i][XX] += fij_r * deltaX;
					fpp[i][YY] += fij_r * deltaY;
					fpp[i][ZZ] += fij_r * deltaZ;
				}
			}
		}
	}
}

/* gcdWaveMultiplier
 * [GCD] Scalar waveform multiplier, shared by the CPM voltage waveform and the
 * GCD charge/current waveform. It reproduces the shapes of the CPMVoltageMode
 * 1..9 blocks in pme.c, but as a single scalar so that the same shape can drive
 * either UserSetPot (CPM) or GCDQ (GCD).
 *
 *   waveMode : shape index 1..9 (pme.c passes |CPMVoltageMode|)
 *   cycleStart, cycleEnd : cycle window as fractions of the period
 *   index_potential : charge-solve step counter (phase)
 *   period : GCDPstep (number of charge-solve steps per period)
 *
 * Returns 0 outside the cycle window (when cycleEnd > 0).
 */
real gcdWaveMultiplier(int waveMode, real cycleStart, real cycleEnd, int index_potential, int period)
{
	real pct, d, mult;

	if (period <= 0)
	{
		return 1.0;
	}
	pct = cycleStart + (real)index_potential / (real)period;
	if (pct > cycleEnd && cycleEnd > 0.0)
	{
		return 0.0;
	}
	d = pct - floor(pct);

	mult = 1.0;
	switch (waveMode)
	{
		case 1: /* square, bipolar */
			mult = (d < 0.5) ? 1.0 : -1.0;
			break;
		case 2: /* triangle, bipolar: 0 -> +1 -> -1 -> 0 */
			if (d < 0.25)
				mult = 4.0 * d;
			else if (d < 0.75)
				mult = 1.0 - 4.0 * (d - 0.25);
			else
				mult = -1.0 + 4.0 * (d - 0.75);
			break;
		case 3: /* sine, bipolar */
			mult = sin(2.0 * M_PI * d);
			break;
		case 4: /* square, positive half only */
			mult = (d < 0.5) ? 1.0 : 0.0;
			break;
		case 5: /* triangle, positive half then rest */
			if (d < 0.25)
				mult = 4.0 * d;
			else if (d < 0.5)
				mult = 1.0 - 4.0 * (d - 0.25);
			else
				mult = 0.0;
			break;
		case 6: /* sine, positive half then rest */
			mult = (d < 0.5) ? sin(2.0 * M_PI * d) : 0.0;
			break;
		case 7: /* constant until the end of the cycle window */
			mult = 1.0;
			break;
		case 8: /* rectified triangle: two positive humps */
			if (d < 0.25)
				mult = 4.0 * d;
			else if (d < 0.75)
				mult = fabs(1.0 - 4.0 * (d - 0.25));
			else
				mult = fabs(-1.0 + 4.0 * (d - 0.75));
			break;
		case 9: /* rectified sine */
			mult = fabs(sin(2.0 * M_PI * d));
			break;
		default: /* 0 / unknown: unlimited constant */
			mult = 1.0;
			break;
	}
	return mult;
}

/* getChargeOfElectrode
 * Constant-potential solve: obtain the induced electrode charges from the
 * external driving potential using the pre-computed inverse interaction matrix.
 *
 * The linear system has dimension dim = NUserSelectGrid + 1:
 *   - the first NUserSelectGrid entries are the electrode sites,
 *   - the extra row/column carries the extra unknown used to constrain the
 *     electrode subsystem (charge neutrality / current constraint).
 * The solution Q = inv_MatrixA * V_extern is scaled by evscale and written to
 * chargeA and externElectrodeCharge.
 *
 * NOTE: the commented-out code below is the previous formulation, which used
 * two extra unknowns (ElectrodeChargeplus2 / VectorBplus2, dimension
 * NUserSelectGrid + 2) for the constant-current (GCD) constraint. It is kept
 * for reference only and has been replaced by the _ext formulation below.
 */
void getChargeOfElectrode(gmx_pme_t pme, t_commrec *cr, int NUserSelectGrid, float *inv_MatrixA, real *externElectrodePot, double *externElectrodeCharge, real *chargeA, real *Phiofelectrode_cc)
{
	/* [parallel] Row-split of the matrix-vector product. Each rank computes a
	 * contiguous slice of the solution rows; the partial results are reduced
	 * with gmx_sumd so every rank ends up with the full solution. This avoids
	 * replicating the O(N^2) matvec on every rank, which saturated the memory
	 * bandwidth and made higher -ntmpi slower. */
	int rank   = 0;
	int nranks = 1;
	if (cr != NULL)
	{
		rank   = cr->nodeid;
		nranks = cr->nnodes;
	}
	if (nranks < 1)
	{
		nranks = 1;
	}
	// static double *ElectrodeCharge;
	// static double *ElectrodeChargeplus2;
	// static double *VectorBplus2; /* for constant current */
	/* charge tuning */
	// static double *dElectrodeCharge1V, sumCharge1V = 0.0;
	/* [parallel] thread-local per-rank (original: static int bFirst = 1;) */
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;
	int i, ii;
	// real nowQset;
	// static float *Usersetcurrents; // for current
	// static int index_current = 0;
	// static int numofcurrents;
	/* Solve work vectors; [parallel] thread-local per-rank (original:
	 *   static double *ElectrodeCharge_ext; static double *VectorB_ext;)
	 */
	static GMX_GCD_THREAD_LOCAL double *ElectrodeCharge_ext;   
    static GMX_GCD_THREAD_LOCAL double *VectorB_ext;           
	/* System size: NUserSelectGrid electrode sites plus one constraint unknown. */
	// int dim = NUserSelectGrid + 1;
	/* [GCD] Constant current (GCD) uses two constraint unknowns (one per
	 * electrode group), i.e. an N+2 system; constant potential (CPM) keeps
	 * the original N+1 system. */
	int dim = NUserSelectGrid + (gcd_constant_current ? 2 : 1);
	if (bFirst)
	{
		// ElectrodeCharge = CreateVector2Double(NUserSelectGrid);
		// ElectrodeChargeplus2 = CreateVector2Double(NUserSelectGrid + 2);
		// VectorBplus2 = CreateVector2Double(NUserSelectGrid + 2);
		ElectrodeCharge_ext = CreateVector2Double(dim);
        VectorB_ext         = CreateVector2Double(dim);
		bFirst = 0; 

		// char CPMtemp[36];
		// int idxx;
	}

	/* initialize */
	// for (i = 0; i < NUserSelectGrid; i++)
	// {
	// 	ElectrodeCharge[i] = 0.0;
	// }
	// for (i = 0; i < NUserSelectGrid + 2; i++)
	// {
	// 	ElectrodeChargeplus2[i] = 0.0;
	// 	VectorBplus2[i] = 0.0;
	// }
	// for (i = 0; i < NUserSelectGrid; i++)
	// {
	// 	VectorBplus2[i] = externElectrodePot[i];
	// }



	/* Reset the work vectors. */
	for (i = 0; i < dim; i++)
    {
        ElectrodeCharge_ext[i] = 0.0;
        VectorB_ext[i]         = 0.0;
    }

	/* Right-hand side: the external driving potentials of the electrode sites.
	 * The last entry is the constraint unknown and is set to zero here.
	 */
	for (i = 0; i < NUserSelectGrid; i++)
    {
        VectorB_ext[i] = externElectrodePot[i];
    }
    // VectorB_ext[NUserSelectGrid] = 0.0;
	/* [GCD] For constant current the last two right-hand-side entries are the
	 * target electrode charges of the positive/negative electrode groups.
	 * Sign convention: the UserSetPot>0 ("positive") group carries +nowQset,
	 * so that a positive GCDQ charges it positively, consistent with CPM
	 * (a +V electrode is positively charged). The original code had the
	 * opposite assignment; kept for reference:
	 *   VectorBplus2[N]   = -nowQset / evscale;
	 *   VectorBplus2[N+1] = +nowQset / evscale;
	 * For constant potential only the single constraint entry is zero. */
	if (gcd_constant_current)
	{
		VectorB_ext[NUserSelectGrid]     =  gcd_nowQset / evscale;
		VectorB_ext[NUserSelectGrid + 1] = -gcd_nowQset / evscale;
	}
	else
	{
		VectorB_ext[NUserSelectGrid] = 0.0;
	}

	// add nowQ
	// nowQset = index_current % GCDPstep;
	// if (nowQset < (GCDPstep / 2))
	// 	nowQset = GCDQ * nowQset / (GCDPstep / 2);
	// else
	// 	nowQset = 2 * GCDQ - GCDQ * nowQset / (GCDPstep / 2);
	// VectorBplus2[NUserSelectGrid] = -1 * nowQset / evscale;
	// VectorBplus2[NUserSelectGrid + 1] = nowQset / evscale;
	// index_current++;

	/* Matrix multiple */
	// for (i = 0; i < NUserSelectGrid + 2; i++)
	// for (i = 0; i < NUserSelectGrid; i++)
	// {
	// 	// for (ii = 0; ii < NUserSelectGrid + 2; ii++)
	// 	for (ii = 0; ii < NUserSelectGrid; ii++)
	// 	{
	// 		// ElectrodeChargeplus2[i] = ElectrodeChargeplus2[i] + inv_MatrixA[i * (2 + NUserSelectGrid) + ii] * VectorBplus2[ii];
			
    //         ElectrodeCharge[i] += inv_MatrixA[i * NUserSelectGrid + ii] * externElectrodePot[ii];
	// 		// printf("ElectrodeCharge[%d] = %f\n", i, ElectrodeCharge[i]);
	// 		//printf("%d %d %f %f \n",i,i*NUserSelectGrid+ii,inv_MatrixA[i*NUserSelectGrid+ii],externElectrodePot[ii]);
	// 	}
	// }


	/* Matrix-vector product Q = inv_MatrixA * V_extern.
	 * Only the first NUserSelectGrid components are electrode charges.
	 */
	// for (i = 0; i < NUserSelectGrid; i++)
	/* [GCD] CPM only needs the first NUserSelectGrid rows (the electrode
	 * charges). GCD also needs the two extra rows, which hold the solved
	 * electrode potentials that are reported as output. */
	int nrow = gcd_constant_current ? dim : NUserSelectGrid;
	/* [parallel] Each rank computes a contiguous slice [i0, i1) of the rows. */
	{
		int rows_per = (nrow + nranks - 1) / nranks;
		int i0       = rank * rows_per;
		int i1       = i0 + rows_per;
		if (i0 > nrow) i0 = nrow;
		if (i1 > nrow) i1 = nrow;
		for (i = i0; i < i1; i++)
		{
			for (ii = 0; ii < dim; ii++)
			{
				/* inv_MatrixA holds only rows [i0, i1) (memory split). */
				ElectrodeCharge_ext[i] += inv_MatrixA[(i - i0) * dim + ii] * VectorB_ext[ii];
			}
		}
	}
	/* [parallel] Reduce the partial rows; afterwards every rank holds the
	 * full solution, so the output below stays replicated as before. */
	if (nranks > 1)
	{
		gmx_sumd(nrow, ElectrodeCharge_ext, cr);
	}

	/* [GCD] The two extra unknowns are the solved electrode potentials. The
	 * original assignment is kept commented just below. */
	if (gcd_constant_current)
	{
		Phiofelectrode_cc[0] = ElectrodeCharge_ext[NUserSelectGrid];
		Phiofelectrode_cc[1] = ElectrodeCharge_ext[NUserSelectGrid + 1];
	}




	// Phiofelectrode_cc[0] = ElectrodeChargeplus2[NUserSelectGrid];
	// Phiofelectrode_cc[1] = ElectrodeChargeplus2[NUserSelectGrid + 1];
	// if (0)
	// {
		// printf("potential of electrode %f %f \n", ElectrodeChargeplus2[NUserSelectGrid], ElectrodeChargeplus2[NUserSelectGrid + 1]);
	// }
	// for (i = 0; i < NUserSelectGrid; i++)
	// {
	// 	ElectrodeCharge[i] = ElectrodeChargeplus2[i];
	// }

	/* transfer to extern variables */
	// for (i = 0; i < NUserSelectGrid; i++)
	// {
	// 	externElectrodeCharge[i] = evscale * ElectrodeCharge[i];
	// 	chargeA[i] = evscale * ElectrodeCharge[i];
	// 	// printf("%d \t %f\n",i,chargeA[i]);
	// 	// printf("evscale = %f\n", evscale);
	// 	// real onedivideevscale = 1.0 / evscale;
	// 	// printf("onedivideevscale = %f\n", onedivideevscale);
	// 	// printf("externElectrodeCharge[%d] = %f\n", i, externElectrodeCharge[i]);
	// 	// printf("chargeA[%d] = %f\n", i, chargeA[i]);
	// }

	/* Convert the solved charges to GROMACS units (evscale) and store them in
	 * both the diagnostic array and the charge array used by the solver.
	 */
    for (i = 0; i < NUserSelectGrid; i++)
    {
        externElectrodeCharge[i] = evscale * ElectrodeCharge_ext[i];
        chargeA[i]               = evscale * ElectrodeCharge_ext[i];
    }

}
/* force_callz
 * Add the electrode-bulk real-space forces.
 *
 * For every bulk atom i (index >= NUserSelectGrid) and every electrode site j
 * the force is minus the gradient of the same short-range kernel that is used
 * for the potential in getPhiOfElectrode:
 *   f_ij = ONE_4PI_EPS0/eps_r * q_i * q_j *
 *          [ 2a/sqrt(pi) exp(-a^2 r^2)/r^2 + erfc(a r)/r^3
 *            - ( 2e/sqrt(pi) exp(-e^2 r^2)/r^2 + erfc(e r)/r^3 ) ]
 * with a = Ewald coefficient and e = eta. The result is accumulated into
 * atc->f[i]. chargeA holds the induced electrode charges from
 * getChargeOfElectrode().
 */
void force_callz(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
				 real *UserSelectPosition, real *UserSetPot, real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec, real *chargeA)
{
	/* Cached geometry and kernel constants.
	 * [parallel] thread-local per-rank (original shared declarations:
	 *   static int natoms, order;
	 *   static int nx, ny, nz, pnx, pny, pnz;
	 *   static real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ,
	 *               alpha, alpha2, alpha3, eta, eta2, eta3, rcutoff2, sqrtM_PI;
	 *   static int bFirst = 1;)
	 */
	static GMX_GCD_THREAD_LOCAL int natoms, order;
	static GMX_GCD_THREAD_LOCAL int nx, ny, nz, pnx, pny, pnz;
	static GMX_GCD_THREAD_LOCAL real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ, alpha, alpha2, alpha3, eta, eta2, eta3, rcutoff2, sqrtM_PI;
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;

	int i, j, i0, j0, k0, pmeidx, index;
	int *idxptr;
	real qn, qelectrode, xnX, xnY, xnZ, deltaX, deltaY, deltaZ, rij, rij2, rij3, fij_r;

	if (bFirst)
	{
		printf("g_ewald = %f\n", ewaldcoeff);
		order = pme->pme_order;
		natoms = atc->n;
		nx = pme->nkx;
		ny = pme->nky;
		nz = pme->nkz;
		pnx = pme->pmegrid_nx;
		pny = pme->pmegrid_ny;
		pnz = pme->pmegrid_nz;
		spacing_x = box[XX][XX] / nx;
		spacing_y = box[YY][YY] / ny;
		spacing_z = box[ZZ][ZZ] / nz;
		boxX = box[XX][XX];
		boxY = box[YY][YY];
		boxZ = box[ZZ][ZZ];
		alpha = ewaldcoeff;
		alpha2 = alpha * alpha;
		alpha3 = alpha * alpha * alpha;
		eta = 19.79;
		eta2 = eta * eta;
		eta3 = eta * eta * eta;
		rcutoff2 = rcutoff * rcutoff;
		sqrtM_PI = sqrt(M_PI);
		bFirst = 0;
	}

	for (i = 0; i < natoms; i++)
	{
			if (gcd_is_electrode_atom(i))
			{
				continue;
			}
			qn = atc->q[i];
			xnX = atc->x[i][XX];
			xnY = atc->x[i][YY];
			xnZ = atc->x[i][ZZ];

			if ((qn != 0))
			{
				//printf("the previous force on %d atom is x=%f\t y=%f\t z=%f\n",i,atc->f[i][XX], atc->f[i][YY], atc->f[i][ZZ]);
				for (j = 0; j < NUserSelectGrid; j++)
				{
					/* [parallel] record j's charge lives on atom gcd_atom_of_record(j). */
					qelectrode = chargeA[gcd_atom_of_record(j)];
					deltaX = xnX - UserSelectPosition[3 * j];
					if (fabsf(deltaX) > (boxX / 2))
					{
						if (deltaX < 0)
							deltaX = boxX + deltaX;
						else
							deltaX = -boxX + deltaX;
					}
					deltaY = xnY - UserSelectPosition[3 * j + 1];
					if (fabsf(deltaY) > (boxY / 2))
					{
						if (deltaY < 0)
							deltaY = boxY + deltaY;
						else
							deltaY = -boxY + deltaY;
					}
					deltaZ = xnZ - UserSelectPosition[3 * j + 2];
					if (fabsf(deltaZ) > (boxZ / 2))
					{
						if (deltaZ < 0)
							deltaZ = boxZ + deltaZ;
						else
							deltaZ = -boxZ + deltaZ;
					}

					if (fabsf(deltaX) < rcutoff && fabsf(deltaY) < rcutoff && fabsf(deltaZ) < rcutoff)
					{
						rij2 = deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ;
						if (rij2 < rcutoff2)
						{
							rij = sqrt(deltaX * deltaX + deltaY * deltaY + deltaZ * deltaZ);
							rij3 = rij * rij2;
							//fij_r = ONE_4PI_EPS0/pme->epsilon_r*qn*qelectrode*(alpha3*pmecalcFSR(alpha2*rij2)-eta3*pmecalcFSR(eta2*rij2));
							fij_r = 2 * alpha * exp(-alpha2 * rij2) / (sqrtM_PI * rij2) + erfc(alpha * rij) / (rij3) - (2 * eta * exp(-eta2 * rij2) / (sqrtM_PI * rij2) + erfc(eta * rij) / (rij3));
							fij_r = ONE_4PI_EPS0 / pme->epsilon_r * qn * qelectrode * fij_r;
							atc->f[i][XX] += fij_r * deltaX;
							atc->f[i][YY] += fij_r * deltaY;
							atc->f[i][ZZ] += fij_r * deltaZ;
						}
					}
				}
				//printf("the force on %d atom is x=%f\t y=%f\t z=%f\n",i,atc->f[i][XX], atc->f[i][YY], atc->f[i][ZZ]);
			}
		
	}
}

/* getPhiOfBulk
 * Average the real-space PME potential grid over the bulk slab delimited by
 * boundary[0] and boundary[1] (a z range). When the 3DC geometry is used the
 * constant-field term is added. The mean potential is returned through
 * externBulkPot (diagnostic output, usually accumulated over several steps).
 */
void getPhiOfBulk(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, matrix box, real *boundary, double *externBulkPot)
{
	/* Cached geometry.
	 * [parallel] thread-local per-rank (original shared declarations:
	 *   static int natoms, order;
	 *   static int nx, ny, nz, pnx, pny, pnz, calnx, calny, calnz;
	 *   static real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ;
	 *   static int bFirst = 1;)
	 */
	static GMX_GCD_THREAD_LOCAL int natoms, order;
	static GMX_GCD_THREAD_LOCAL int nx, ny, nz, pnx, pny, pnz, calnx, calny, calnz;
	static GMX_GCD_THREAD_LOCAL real spacing_x, spacing_y, spacing_z, boxX, boxY, boxZ;
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;
	real xnZ;
	int boundary_low, boundary_top, loopN;
	int index, i0, j0, k0, pmeidx;
	double bulkpot;
	if (bFirst)
	{
		order = pme->pme_order;
		natoms = atc->n;
		nx = pme->nkx;
		ny = pme->nky;
		nz = pme->nkz;
		pnx = pme->pmegrid_nx;
		pny = pme->pmegrid_ny;
		pnz = pme->pmegrid_nz;
		spacing_x = box[XX][XX] / nx;
		spacing_y = box[YY][YY] / ny;
		spacing_z = box[ZZ][ZZ] / nz;
		boxX = box[XX][XX];
		boxY = box[YY][YY];
		boxZ = box[ZZ][ZZ];

		bFirst = 0;
	}
	boundary_low = (int)((boundary[0] + MK_INT) / spacing_z);
	boundary_top = (int)((boundary[1] + MK_INT) / spacing_z);
	calnx = nx;
	calny = ny;
	calnz = boundary_top - boundary_low + 1;
	if (calnz < 0)
	{
		printf("boundary_top %f is smaller than boundary_low %f\n", boundary[0], boundary[1]);
		exit(0);
	}
	loopN = calnx * calny * calnz;

	bulkpot = 0;

	for (index = 0; index < loopN; index++)
	{
		i0 = index / (calny * calnz); //
		j0 = index / calnz - i0 * calny;
		k0 = index % calnz;
		i0 = i0 + (order / 2 - 1);
		j0 = j0 + (order / 2 - 1);
		k0 = k0 + (order / 2 - 1) + boundary_low;
		xnZ = (k0 - (order / 2 - 1)) * spacing_z;
		pmeidx = (i0 * pny + j0) * pnz + k0;
		/* debug */
		if (0)
		{
			if (i0 == 1 && j0 == 1)
			{
				printf("i0=%d, j0=%d, k0=%d,grid[%d]=%f\n", i0, j0, k0, pmeidx, potUnit * grid[pmeidx]);
			}
		}
		if (ThreedOrThreedc == 1)
		{
			bulkpot += grid[pmeidx] + ElectricField * (xnZ - boxZ / 2); //
		}
		else
		{
			bulkpot += grid[pmeidx];
		}
	}
	*externBulkPot = bulkpot / loopN;
}

/* getPhiOfBulkDD
 * [parallel] Distributed variant of getPhiOfBulk. Each rank sums the slab grid
 * points that fall inside its local pmegrid core, and the per-rank sums and
 * counts are reduced across ranks. No full-grid gather is needed.
 */
void getPhiOfBulkDD(gmx_pme_t pme, real *grid, const int *ndata, const int *start,
					matrix box, real *boundary, t_commrec *cr, double *externBulkPot)
{
	int order;
	int nx, ny, nz, calnx, calny, calnz;
	real spacing_z, boxZ;
	int boundary_low, boundary_top, loopN;
	int index, i0, j0, k0, gi, gj, gk, lx, ly, lz, pny, pnz;
	double bulkpot, cnt;
	real xnZ;

	order = pme->pme_order;
	nx = pme->nkx;
	ny = pme->nky;
	nz = pme->nkz;
	pny = pme->pmegrid_ny;
	pnz = pme->pmegrid_nz;
	spacing_z = box[ZZ][ZZ] / nz;
	boxZ = box[ZZ][ZZ];

	boundary_low = (int)((boundary[0] + MK_INT) / spacing_z);
	boundary_top = (int)((boundary[1] + MK_INT) / spacing_z);
	calnx = nx;
	calny = ny;
	calnz = boundary_top - boundary_low + 1;
	if (calnz < 0)
	{
		printf("boundary_top %f is smaller than boundary_low %f\n", boundary[0], boundary[1]);
		exit(0);
	}
	loopN = calnx * calny * calnz;

	bulkpot = 0;
	cnt = 0;

	for (index = 0; index < loopN; index++)
	{
		i0 = index / (calny * calnz);
		j0 = index / calnz - i0 * calny;
		k0 = index % calnz;
		i0 = i0 + (order / 2 - 1);
		j0 = j0 + (order / 2 - 1);
		k0 = k0 + (order / 2 - 1) + boundary_low;
		xnZ = (k0 - (order / 2 - 1)) * spacing_z;
		/* Wrap the grid indices over the periodic full grid and keep only the
		 * points that this rank owns (its local core). */
		gi = i0 % nx;
		gj = j0 % ny;
		gk = k0 % nz;
		if (gi < start[XX] || gi >= start[XX] + ndata[XX]) continue;
		if (gj < start[YY] || gj >= start[YY] + ndata[YY]) continue;
		if (gk < start[ZZ] || gk >= start[ZZ] + ndata[ZZ]) continue;
		lx = gi - start[XX];
		ly = gj - start[YY];
		lz = gk - start[ZZ];
		if (ThreedOrThreedc == 1)
		{
			bulkpot += grid[(lx * pny + ly) * pnz + lz] + ElectricField * (xnZ - boxZ / 2);
		}
		else
		{
			bulkpot += grid[(lx * pny + ly) * pnz + lz];
		}
		cnt += 1.0;
	}
	gmx_sumd(1, &bulkpot, cr);
	gmx_sumd(1, &cnt, cr);
	*externBulkPot = bulkpot / cnt;
}

/* getPhiOfElectrodeRerun
 * Reconstruct the electrode potentials from a stored electrode-charge
 * trajectory (rerun mode) with the forward matrix product
 *   V_i = sum_j MatrixA[i][j] * Q_j,
 * then add the previously stored real- and reciprocal-space parts. The average
 * potentials over the positive and negative electrode halves are returned via
 * externAvePosPot and externAveNegPot.
 */
void getPhiOfElectrodeRerun(gmx_pme_t pme, int NUserSelectGrid, float *MatrixA, real *electrodeReal, real *electrodeRec,
							double *electrodeCharge, double *externAllElectrodePot, double *externAvePosPot, double *externAveNegPot)
{
	/* [parallel] thread-local per-rank (original shared declarations:
	 *   static double *allElectrodePot; static int bFirst = 1;)
	 */
	static GMX_GCD_THREAD_LOCAL double *allElectrodePot;
	static GMX_GCD_THREAD_LOCAL int bFirst = 1;
	double avePosPot = 0.0, aveNegPot = 0.0;
	int i, ii;
	if (bFirst)
	{
		allElectrodePot = CreateVector2Double(NUserSelectGrid);
		bFirst = 0; 
	}

	/* initialize */
	for (i = 0; i < NUserSelectGrid; i++)
	{
		allElectrodePot[i] = 0.0;
	}

	/* Matrix multiple */
	for (i = 0; i < NUserSelectGrid; i++)
	{
		for (ii = 0; ii < NUserSelectGrid; ii++)
		{
			allElectrodePot[i] = allElectrodePot[i] + MatrixA[i * NUserSelectGrid + ii] * electrodeCharge[ii];
			//printf("%d %d %f %f \n",i,i*NUserSelectGrid+ii,MatrixA[i*NUserSelectGrid+ii],electrodeCharge[ii]);
		}
	}

	/* transfer to extern variables */
	for (i = 0; i < NUserSelectGrid; i++)
	{
		externAllElectrodePot[i] = allElectrodePot[i] / evscale + (electrodeReal[i] + electrodeRec[i]) * potUnit;
		//printf("%d \t %f \t %f \t %f \t %f\n",i,externAllElectrodePot[i], allElectrodePot[i]/evscale, electrodeReal[i]*potUnit, electrodeRec[i]*potUnit);
	}

	for (i = 0; i < (NUserSelectGrid / 2); i++)
	{
		avePosPot += externAllElectrodePot[i];
		aveNegPot += externAllElectrodePot[i + NUserSelectGrid / 2];
	}
	*externAvePosPot = avePosPot / (NUserSelectGrid / 2);
	*externAveNegPot = aveNegPot / (NUserSelectGrid / 2);
}
