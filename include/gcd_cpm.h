
extern int pbc_int(int i,int N);

/* [parallel] Electrode-record <-> global-atom index mapping (from itpgcd.bin
 * UserElectrodeID). The two are not necessarily equal. */
extern void gcd_build_atom_map(const int *userElectrodeID, int nrec, int nallatoms);
extern int  gcd_is_electrode_atom(int g);
extern int  gcd_record_of_atom(int g);
extern int  gcd_atom_of_record(int j);

extern real *** CreateCubic_pme(int rows,int cols,int lays);


extern real * CreateCubic2(int rows,int cols,int lays);


extern real * CreateMatrix2(int rows,int cols);


extern real * CreateVector2(int rows);


extern double * CreateVector2Double(int rows);


extern float * CreateVector2Float(int rows);


extern int * CreateVector2Int(int rows);


extern float pmecalcFSR(float z2);


extern void getPot3D(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, real rcutoff, matrix box, int *potgrid, real *externpotSum, real *externpotReal, real *externpotRec, real ewaldcoeff);

extern void getPhiOfElectrode(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, pme_atomcomm_t *atcForSpline, real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
					    real *UserSelectPosition, real *UserSetPot, real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec);						

/* [parallel] Multi-rank (DD) variants: work on the local home atoms and the
 * full gathered potential grid. */
extern real getPhiKOfElectrodeFull(gmx_pme_t pme, real *fullgrid, pme_atomcomm_t *atc, int atomID);

/* [parallel] Distributed interpolation over the local pmegrid core. */
extern real getPhiKOfElectrodeDist(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, int atomID,
					    const int *ndata, const int *start);

extern void getPhiOfElectrodeDD(gmx_pme_t pme, real *grid, const int *ndata, const int *start,
					    rvec *xpp, real *qpp, int homenr, int *gatindex,
					    pme_atomcomm_t *atcForSpline,
					    real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
					    real *UserSelectPosition, real *UserSetPot,
					    real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec,
					    t_commrec *cr);

extern void force_callzDD(gmx_pme_t pme, rvec *xpp, rvec *fpp, real *qpp, int homenr, int *gatindex,
					   real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid,
					   real *UserSelectPosition, real *Qglob);

extern void getChargeOfElectrode(gmx_pme_t pme, t_commrec *cr, int NUserSelectGrid, float  *inv_MatrixA, real *externElectrodePot, double *externElectrodeCharge, real *chargeA, real *Phiofelectrode_cc);

/* [GCD] Scalar waveform multiplier shared by the CPM (voltage) and GCD
 * (charge/current) waveforms. waveMode is the shape index 1..9 (the absolute
 * value of CPMVoltageMode); cycleStart/cycleEnd are the cycle-window fractions
 * and period is GCDPstep. Returns the factor the base amplitude (UserSetPot for
 * CPM, GCDQ for GCD) is multiplied by, or 0 outside the cycle window. */
extern real gcdWaveMultiplier(int waveMode, real cycleStart, real cycleEnd, int index_potential, int period);


extern void force_callz(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, real rcutoff, matrix box, real ewaldcoeff, int NUserSelectGrid, 
						real *UserSelectPosition, real *UserSetPot, real *externElectrodePot, real *externElectrodeReal, real *externElectrodeRec, real *chargeA);


extern void getPhiOfElectrodeRerun(gmx_pme_t pme, int NUserSelectGrid, float *MatrixA, real *electrodeReal, real *electrodeRec, 
							double *electrodeCharge, double *externAllElectrodePot, double *externAvePosPot, double *externAveNegPot);


extern void getPhiOfBulk(gmx_pme_t pme, real *grid, pme_atomcomm_t *atc, matrix box, real *boundary, double *externBulkPot);

extern void getPhiOfBulkDD(gmx_pme_t pme, real *grid, const int *ndata, const int *start,
					    matrix box, real *boundary, t_commrec *cr, double *externBulkPot);
