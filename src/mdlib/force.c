/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright (c) 1991-2000, University of Groningen, The Netherlands.
 * Copyright (c) 2001-2004, The GROMACS development team,
 * check out http://www.gromacs.org for more information.
 * Copyright (c) 2012,2013, by the GROMACS development team, led by
 * David van der Spoel, Berk Hess, Erik Lindahl, and including many
 * others, as listed in the AUTHORS file in the top-level source
 * directory and at http://www.gromacs.org.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * http://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at http://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out http://www.gromacs.org.
 */
#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <math.h>
#include <string.h>
#include <assert.h>
#include "sysstuff.h"
#include "typedefs.h"
#include "macros.h"
#include "smalloc.h"
#include "macros.h"
#include "physics.h"
#include "force.h"
#include "nonbonded.h"
#include "names.h"
#include "network.h"
#include "pbc.h"
#include "ns.h"
#include "nrnb.h"
#include "bondf.h"
#include "mshift.h"
#include "txtdump.h"
#include "coulomb.h"
#include "pme.h"
#include "pme_internalDataStructure.h"
#include "gcd_cpm.h"
#include "mdrun.h"
#include "domdec.h"
#include "partdec.h"
#include "qmmm.h"
#include "mpelogging.h"
#include "gmx_omp_nthreads.h"

/* [config] GCD/CPM file names, set from mdrun command-line options
 * (-cpmcontrol / -cpmcharge); defined in gcd_cpm.c. */
extern char *gcd_control_file;
extern char *gcd_charge_file;
extern char *gcd_restart_file;
extern GMX_GCD_THREAD_LOCAL gmx_large_int_t gcd_current_step;

/* Three global variables for 3DC correction.
 * [parallel] Per-rank state (see include/pme.h). The original shared
 * definitions are kept for reference:
 *   real ElectricField; real ONE_4pi_eps; int ThreedOrThreedc;
 *   int GCDPstep; real GCDQ;
 */
 // add 2 parameter for GCD
GMX_GCD_THREAD_LOCAL real ElectricField;
GMX_GCD_THREAD_LOCAL real ONE_4pi_eps;
GMX_GCD_THREAD_LOCAL int  ThreedOrThreedc;
GMX_GCD_THREAD_LOCAL int GCDPstep;
GMX_GCD_THREAD_LOCAL real GCDQ;
void ns(FILE              *fp,
        t_forcerec        *fr,
        rvec               x[],
        matrix             box,
        gmx_groups_t      *groups,
        t_grpopts         *opts,
        gmx_localtop_t    *top,
        t_mdatoms         *md,
        t_commrec         *cr,
        t_nrnb            *nrnb,
        real              *lambda,
        real              *dvdlambda,
        gmx_grppairener_t *grppener,
        gmx_bool           bFillGrid,
        gmx_bool           bDoLongRangeNS)
{
    char   *ptr;
    int     nsearch;
    
    GMX_MPE_LOG(ev_ns_start);
    if (!fr->ns.nblist_initialized)
    {
        init_neighbor_list(fp, fr, md->homenr);
    }

    if (fr->bTwinRange)
    {
        fr->nlr = 0;
    }

    nsearch = search_neighbours(fp, fr, x, box, top, groups, cr, nrnb, md,
                                lambda, dvdlambda, grppener,
                                bFillGrid, bDoLongRangeNS, TRUE);
    if (debug)
    {
        fprintf(debug, "nsearch = %d\n", nsearch);
    }

    /* Check whether we have to do dynamic load balancing */
    /*if ((nsb->nstDlb > 0) && (mod(step,nsb->nstDlb) == 0))
       count_nb(cr,nsb,&(top->blocks[ebCGS]),nns,fr->nlr,
       &(top->idef),opts->ngener);
     */
    if (fr->ns.dump_nl > 0)
    {
        dump_nblist(fp, cr, fr, fr->ns.dump_nl);
    }

    GMX_MPE_LOG(ev_ns_finish);
}

static void reduce_thread_forces(int n, rvec *f,
                                 tensor vir,
                                 real *Vcorr,
                                 int efpt_ind, real *dvdl,
                                 int nthreads, f_thread_t *f_t)
{
    int t, i;

    /* This reduction can run over any number of threads */
#pragma omp parallel for num_threads(gmx_omp_nthreads_get(emntBonded)) private(t) schedule(static)
    for (i = 0; i < n; i++)
    {
        for (t = 1; t < nthreads; t++)
        {
            rvec_inc(f[i], f_t[t].f[i]);
        }
    }
    for (t = 1; t < nthreads; t++)
    {
        *Vcorr += f_t[t].Vcorr;
        *dvdl  += f_t[t].dvdl[efpt_ind];
        m_add(vir, f_t[t].vir, vir);
    }
}

/* ------------------------------------------------------------------
 * GCD/CPM electrode state.
 * [parallel] Thread-local per rank. Moved to file scope (was inside
 * do_force_lowlevel) so that the solved electrode charges can be
 * re-applied to md->chargeA from outside, see
 * gcd_reapply_electrode_charges(). The original in-function
 * declarations are kept (commented) for reference.
 * ------------------------------------------------------------------ */
static GMX_GCD_THREAD_LOCAL int bFirst = 1, bCalculatQ = 1, CalcQcounter = 0, NelectrodeAtom, NelectrodeAtomOuter, NelectrodeAtomInner, CalcQfreq, OutQfreq;
static GMX_GCD_THREAD_LOCAL real *ElectrodeQ, *ElectrodeQ_avg;
/* [config] Electrode-charge output stream (master rank only). Opened in the
 * bFirst block from gcd_charge_file; falls back to stdout if it cannot be
 * opened. */
static GMX_GCD_THREAD_LOCAL FILE *GCDChargeOut = NULL;

/* [parallel][fix] Re-apply the last solved electrode charges to
 * md->chargeA for all local atoms (home + communicated).
 *
 * Why this is needed: with domain decomposition the DD (re)partitioning
 * rebuilds md->chargeA from the topology (atoms2md), which resets the
 * electrode atoms to their static (neutral) charge. The Verlet non-bonded
 * kernel copies md->chargeA into its nbnxn buffer at every neighbour
 * search, so if the electrode charges are missing at that moment the
 * real-space Coulomb electrode self-energy disappears (the reported
 * potential stays at the Q=0 value) even though the charge solve itself
 * is correct. ElectrodeQ is replicated on all ranks (gmx_sum), so this
 * needs no communication.
 */
void gcd_reapply_electrode_charges(t_commrec *cr, t_mdatoms *md)
{
    if (ElectrodeQ == NULL || md == NULL)
    {
        return;
    }
    if (DOMAINDECOMP(cr))
    {
        int *gatindex = cr->dd->gatindex;
        int l, g, rec;
        for (l = 0; l < md->nr; l++)
        {
            g   = gatindex[l];
            rec = gcd_record_of_atom(g);
            if (rec >= 0)
            {
                md->chargeA[l] = ElectrodeQ[rec];
            }
        }
    }
    else
    {
        int rec, a;
        for (rec = 0; rec < NelectrodeAtom; rec++)
        {
            a = gcd_atom_of_record(rec);
            if (a >= 0)
            {
                md->chargeA[a] = ElectrodeQ[rec];
            }
        }
    }
}

void do_force_lowlevel(FILE       *fplog,   gmx_large_int_t step,
                       t_forcerec *fr,      t_inputrec *ir,
                       t_idef     *idef,    t_commrec  *cr,
                       t_nrnb     *nrnb,    gmx_wallcycle_t wcycle,
                       t_mdatoms  *md,
                       t_grpopts  *opts,
                       rvec       x[],      history_t  *hist,
                       rvec       f[],
                       rvec       f_longrange[],
                       gmx_enerdata_t *enerd,
                       t_fcdata   *fcd,
                       gmx_mtop_t     *mtop,
                       gmx_localtop_t *top,
                       gmx_genborn_t *born,
                       t_atomtypes *atype,
                       gmx_bool       bBornRadii,
                       matrix     box,
                       t_lambda   *fepvals,
                       real       *lambda,
                       t_graph    *graph,
                       t_blocka   *excl,
                       rvec       mu_tot[],
                       int        flags,
                       float      *cycles_pme)
{
    int         i, j, status, index;
    int         donb_flags;
    gmx_bool    bDoEpot, bSepDVDL, bSB;
    int         pme_flags;
    matrix      boxs;
    rvec        box_size;
    real        Vsr, Vlr, Vcorr = 0;
    t_pbc       pbc;
    real        dvdgb;
    char        buf[22];
    double      clam_i, vlam_i;
    real        dvdl_dum[efptNR], dvdl, dvdl_nb[efptNR], lam_i[efptNR];
    real        dvdlsum;

#ifdef GMX_MPI
    double  t0 = 0.0, t1, t2, t3; /* time measurement for coarse load balancing */
#endif

#define PRINT_SEPDVDL(s, v, dvdlambda) if (bSepDVDL) {fprintf(fplog, sepdvdlformat, s, v, dvdlambda); }

    GMX_MPE_LOG(ev_force_start);
    set_pbc(&pbc, fr->ePBC, box);

    /* reset free energy components */
    for (i = 0; i < efptNR; i++)
    {
        dvdl_nb[i]  = 0;
        dvdl_dum[i] = 0;
    }

    /* Reset box */
    for (i = 0; (i < DIM); i++)
    {
        box_size[i] = box[i][i];
    }

    bSepDVDL = (fr->bSepDVDL && do_per_step(step, ir->nstlog));
    debug_gmx();

    /* do QMMM first if requested */
    if (fr->bQMMM)
    {
        enerd->term[F_EQM] = calculate_QMMM(cr, x, f, fr, md);
    }

    if (bSepDVDL)
    {
        fprintf(fplog, "Step %s: non-bonded V and dVdl for node %d:\n",
                gmx_step_str(step, buf), cr->nodeid);
    }

    /* Call the short range functions all in one go. */
    GMX_MPE_LOG(ev_do_fnbf_start);

#ifdef GMX_MPI
    /*#define TAKETIME ((cr->npmenodes) && (fr->timesteps < 12))*/
#define TAKETIME FALSE
    if (TAKETIME)
    {
        MPI_Barrier(cr->mpi_comm_mygroup);
        t0 = MPI_Wtime();
    }
#endif

    if (ir->nwall)
    {
        /* foreign lambda component for walls */
        dvdl = do_walls(ir, fr, box, md, x, f, lambda[efptVDW],
                        enerd->grpp.ener[egLJSR], nrnb);
        PRINT_SEPDVDL("Walls", 0.0, dvdl);
        enerd->dvdl_lin[efptVDW] += dvdl;
    }

    /* If doing GB, reset dvda and calculate the Born radii */
    if (ir->implicit_solvent)
    {
        wallcycle_sub_start(wcycle, ewcsNONBONDED);

        for (i = 0; i < born->nr; i++)
        {
            fr->dvda[i] = 0;
        }

        if (bBornRadii)
        {
            calc_gb_rad(cr, fr, ir, top, atype, x, &(fr->gblist), born, md, nrnb);
        }

        wallcycle_sub_stop(wcycle, ewcsNONBONDED);
    }

    where();
    /* We only do non-bonded calculation with group scheme here, the verlet
     * calls are done from do_force_cutsVERLET(). */
    if (fr->cutoff_scheme == ecutsGROUP && (flags & GMX_FORCE_NONBONDED))
    {
        donb_flags = 0;
        /* Add short-range interactions */
        donb_flags |= GMX_NONBONDED_DO_SR;

        if (flags & GMX_FORCE_FORCES)
        {
            donb_flags |= GMX_NONBONDED_DO_FORCE;
        }
        if (flags & GMX_FORCE_ENERGY)
        {
            donb_flags |= GMX_NONBONDED_DO_POTENTIAL;
        }
        if (flags & GMX_FORCE_DO_LR)
        {
            donb_flags |= GMX_NONBONDED_DO_LR;
        }

        wallcycle_sub_start(wcycle, ewcsNONBONDED);
        do_nonbonded(cr, fr, x, f, f_longrange, md, excl,
                     &enerd->grpp, box_size, nrnb,
                     lambda, dvdl_nb, -1, -1, donb_flags);

        /* If we do foreign lambda and we have soft-core interactions
         * we have to recalculate the (non-linear) energies contributions.
         */
        if (fepvals->n_lambda > 0 && (flags & GMX_FORCE_DHDL) && fepvals->sc_alpha != 0)
        {
            for (i = 0; i < enerd->n_lambda; i++)
            {
                for (j = 0; j < efptNR; j++)
                {
                    lam_i[j] = (i == 0 ? lambda[j] : fepvals->all_lambda[j][i-1]);
                }
                reset_foreign_enerdata(enerd);
                do_nonbonded(cr, fr, x, f, f_longrange, md, excl,
                             &(enerd->foreign_grpp), box_size, nrnb,
                             lam_i, dvdl_dum, -1, -1,
                             (donb_flags & ~GMX_NONBONDED_DO_FORCE) | GMX_NONBONDED_DO_FOREIGNLAMBDA);
                sum_epot(&ir->opts, &(enerd->foreign_grpp), enerd->foreign_term);
                enerd->enerpart_lambda[i] += enerd->foreign_term[F_EPOT];
            }
        }
        wallcycle_sub_stop(wcycle, ewcsNONBONDED);
        where();
    }

    /* If we are doing GB, calculate bonded forces and apply corrections
     * to the solvation forces */
    /* MRS: Eventually, many need to include free energy contribution here! */
    if (ir->implicit_solvent)
    {
        wallcycle_sub_start(wcycle, ewcsBONDED);
        calc_gb_forces(cr, md, born, top, atype, x, f, fr, idef,
                       ir->gb_algorithm, ir->sa_algorithm, nrnb, bBornRadii, &pbc, graph, enerd);
        wallcycle_sub_stop(wcycle, ewcsBONDED);
    }

#ifdef GMX_MPI
    if (TAKETIME)
    {
        t1          = MPI_Wtime();
        fr->t_fnbf += t1-t0;
    }
#endif

    if (fepvals->sc_alpha != 0)
    {
        enerd->dvdl_nonlin[efptVDW] += dvdl_nb[efptVDW];
    }
    else
    {
        enerd->dvdl_lin[efptVDW] += dvdl_nb[efptVDW];
    }

    if (fepvals->sc_alpha != 0)

    /* even though coulomb part is linear, we already added it, beacuse we
       need to go through the vdw calculation anyway */
    {
        enerd->dvdl_nonlin[efptCOUL] += dvdl_nb[efptCOUL];
    }
    else
    {
        enerd->dvdl_lin[efptCOUL] += dvdl_nb[efptCOUL];
    }

    Vsr = 0;
    if (bSepDVDL)
    {
        for (i = 0; i < enerd->grpp.nener; i++)
        {
            Vsr +=
                (fr->bBHAM ?
                 enerd->grpp.ener[egBHAMSR][i] :
                 enerd->grpp.ener[egLJSR][i])
                + enerd->grpp.ener[egCOULSR][i] + enerd->grpp.ener[egGB][i];
        }
        dvdlsum = dvdl_nb[efptVDW] + dvdl_nb[efptCOUL];
        PRINT_SEPDVDL("VdW and Coulomb SR particle-p.", Vsr, dvdlsum);
    }
    debug_gmx();

    GMX_MPE_LOG(ev_do_fnbf_finish);

    if (debug)
    {
        pr_rvecs(debug, 0, "fshift after SR", fr->fshift, SHIFTS);
    }

    /* Shift the coordinates. Must be done before bonded forces and PPPM,
     * but is also necessary for SHAKE and update, therefore it can NOT
     * go when no bonded forces have to be evaluated.
     */

    /* Here sometimes we would not need to shift with NBFonly,
     * but we do so anyhow for consistency of the returned coordinates.
     */
    if (graph)
    {
        shift_self(graph, box, x);
        if (TRICLINIC(box))
        {
            inc_nrnb(nrnb, eNR_SHIFTX, 2*graph->nnodes);
        }
        else
        {
            inc_nrnb(nrnb, eNR_SHIFTX, graph->nnodes);
        }
    }
    /* Check whether we need to do bondeds or correct for exclusions */
    if (fr->bMolPBC &&
        ((flags & GMX_FORCE_BONDED)
         || EEL_RF(fr->eeltype) || EEL_FULL(fr->eeltype)))
    {
        /* Since all atoms are in the rectangular or triclinic unit-cell,
         * only single box vector shifts (2 in x) are required.
         */
        set_pbc_dd(&pbc, fr->ePBC, cr->dd, TRUE, box);
    }
    debug_gmx();

    if (flags & GMX_FORCE_BONDED)
    {
        GMX_MPE_LOG(ev_calc_bonds_start);

        wallcycle_sub_start(wcycle, ewcsBONDED);
        calc_bonds(fplog, cr->ms,
                   idef, x, hist, f, fr, &pbc, graph, enerd, nrnb, lambda, md, fcd,
                   DOMAINDECOMP(cr) ? cr->dd->gatindex : NULL, atype, born,
                   flags,
                   fr->bSepDVDL && do_per_step(step, ir->nstlog), step);

        /* Check if we have to determine energy differences
         * at foreign lambda's.
         */
        if (fepvals->n_lambda > 0 && (flags & GMX_FORCE_DHDL) &&
            idef->ilsort != ilsortNO_FE)
        {
            if (idef->ilsort != ilsortFE_SORTED)
            {
                gmx_incons("The bonded interactions are not sorted for free energy");
            }
            for (i = 0; i < enerd->n_lambda; i++)
            {
                reset_foreign_enerdata(enerd);
                for (j = 0; j < efptNR; j++)
                {
                    lam_i[j] = (i == 0 ? lambda[j] : fepvals->all_lambda[j][i-1]);
                }
                calc_bonds_lambda(fplog, idef, x, fr, &pbc, graph, &(enerd->foreign_grpp), enerd->foreign_term, nrnb, lam_i, md,
                                  fcd, DOMAINDECOMP(cr) ? cr->dd->gatindex : NULL);
                sum_epot(&ir->opts, &(enerd->foreign_grpp), enerd->foreign_term);
                enerd->enerpart_lambda[i] += enerd->foreign_term[F_EPOT];
            }
        }
        debug_gmx();
        GMX_MPE_LOG(ev_calc_bonds_finish);
        wallcycle_sub_stop(wcycle, ewcsBONDED);
    }

    where();

    *cycles_pme = 0;
    if (EEL_FULL(fr->eeltype))
    {
        bSB = (ir->nwall == 2);
        if (bSB)
        {
            copy_mat(box, boxs);
            svmul(ir->wall_ewald_zfac, boxs[ZZ], boxs[ZZ]);
            box_size[ZZ] *= ir->wall_ewald_zfac;
        }

        clear_mat(fr->vir_el_recip);
        /* ------------------------------------------------------------------
         * GCD/CPM electrode-charge update.
         *
         * This block updates the induced electrode charges with the
         * constant-potential method. It runs every CalcQfreq steps
         * (bCalculatQ) and works in three stages:
         *   1. read the control parameters once and, for the 3DC geometry,
         *      derive the constant external field from the bulk dipole;
         *   2. zero the electrode charges and call gmx_pme_do() with the
         *      bCalcQ flag, which assembles the electrode-site potentials and
         *      solves the induced charges (getPhiOfElectrode /
         *      getChargeOfElectrode); the result is stored in ElectrodeQ;
         *   3. keep the electrode charges for the force calculation and
         *      accumulate/output the layer-charge diagnostics.
         * ------------------------------------------------------------------
         */
		/* GCD control state.
		 * [parallel] Thread-local so every rank keeps its own counters and
		 * buffers. The declarations were moved to file scope so that
		 * gcd_reapply_electrode_charges() can access ElectrodeQ; the original
		 * in-function declarations are kept (commented) for reference:
		 *   static GMX_GCD_THREAD_LOCAL int bFirst = 1, bCalculatQ=1, CalcQcounter=0, NelectrodeAtom, NelectrodeAtomOuter, NelectrodeAtomInner, CalcQfreq, OutQfreq;
		 *   static GMX_GCD_THREAD_LOCAL real *ElectrodeQ, *ElectrodeQ_avg;
		 */
		FILE        *GCDparameters;
        real tmpgcd;
        int trashgcd[99];
		/* [restart] Publish the current global step for pme.c (used by the
		 * CPM restart file). */
		gcd_current_step = step;
		if(bFirst)
		{
			if((GCDparameters = fopen(gcd_control_file,"rb")) == NULL)
			{
				printf("\nNOTE: GCD control parameters (%s) cannot be loaded, mission terminated.\n", gcd_control_file);
				exit(0);
			}
            fread(trashgcd,sizeof(int),4,GCDparameters);
            fread(&tmpgcd,sizeof(real),1,GCDparameters);
            fread(&GCDQ,sizeof(real),1,GCDparameters);
            GCDPstep=(int)(tmpgcd/ir->delta_t);
            /* [GCD] publish the MD time step so pme.c can turn the finite
             * difference of the target charge into a current (e/ps). */
            gcd_dt = ir->delta_t;
            fread(&NelectrodeAtom,sizeof(int),1,GCDparameters);
            fread(&NelectrodeAtomOuter,sizeof(int),1,GCDparameters);
            fread(&NelectrodeAtomInner,sizeof(int),1,GCDparameters);
            fread(&CalcQfreq,sizeof(int),1,GCDparameters);
            fread(&OutQfreq,sizeof(int),1,GCDparameters);
			/* [parallel] Read the rest of itpgcd.bin to obtain UserElectrodeID
			 * (record -> global atom index) and build the index map. The
			 * electrode-record index is NOT necessarily equal to the atom
			 * index, so all code that mixes them must use this map. */
			{
				int   NAllAtoms_f, NUserSelectGrid_f, freqCal_f, freqOut_f, ii_f;
				real  rcutoff_f, bnd_f[4], rec4_f[4];
				int  *uid_f = NULL;
				fread(&NAllAtoms_f, sizeof(int), 1, GCDparameters);
				fread(&rcutoff_f, sizeof(real), 1, GCDparameters);
				fread(&freqCal_f, sizeof(int), 1, GCDparameters);
				fread(&freqOut_f, sizeof(int), 1, GCDparameters);
				fread(bnd_f, sizeof(real), 4, GCDparameters);
				fread(&NUserSelectGrid_f, sizeof(int), 1, GCDparameters);
				snew(uid_f, NUserSelectGrid_f);
				for (ii_f = 0; ii_f < NUserSelectGrid_f; ii_f++)
				{
					fread(rec4_f, sizeof(real), 4, GCDparameters);
					fread(&uid_f[ii_f], sizeof(int), 1, GCDparameters);
				}
				gcd_build_atom_map(uid_f, NUserSelectGrid_f, NAllAtoms_f);
				sfree(uid_f);
			}
            fclose(GCDparameters);
			if (MASTER(cr))
			{
				printf("P = %f, Q = %f ,NelectrodeAtom = %d, OuterAtom = %d, InnerAtom = %d, CalcQfreq = %d, OutQfreq = %d \n", tmpgcd,GCDQ,NelectrodeAtom, NelectrodeAtomOuter, NelectrodeAtomInner, CalcQfreq, OutQfreq);
			}
			/* [parallel] GCD/CPM requires all ranks to do PP+PME: the
			 * electrode-charge reductions use the PP communicator, so
			 * separate PME-only nodes are not supported. */
			if (cr->npmenodes > 0)
			{
				gmx_fatal(FARGS, "GCD/CPM does not support separate PME nodes (-npme > 0); please run with -npme 0.");
			}
			/* [parallel] Particle decomposition is not supported: the GCD/CPM
			 * code relies on domain decomposition (or a single rank). */
			if (PAR(cr) && !DOMAINDECOMP(cr))
			{
				gmx_fatal(FARGS, "GCD/CPM does not support particle decomposition; use domain decomposition (-ntmpi) or a single rank.");
			}
			ElectrodeQ = calloc(NelectrodeAtom, sizeof(real));
			ElectrodeQ_avg = calloc(NelectrodeAtom, sizeof(real));
			/* [config][restart] Open the electrode-charge output file (master
			 * rank only). Written to gcd_charge_file instead of stdout.
			 * [restart] When the run continues from a checkpoint (step > 0)
			 * the existing file is APPENDED to, so the pre-restart charge
			 * history is kept; a fresh run (step == 0) truncates it. The
			 * original fixed "w" mode is kept for reference:
			 *   GCDChargeOut = fopen(gcd_charge_file, "w");
			 */
			if (MASTER(cr))
			{
				GCDChargeOut = fopen(gcd_charge_file, (step > 0) ? "a" : "w");
				if (GCDChargeOut == NULL)
				{
					printf("NOTE: cannot open GCD charge output file '%s', writing charges to stdout.\n", gcd_charge_file);
				}
			}
			bFirst = 0;
		}
		if(CalcQcounter == CalcQfreq)
		{
			bCalculatQ = 1;
			CalcQcounter = 1;
		}
		else
		{
			CalcQcounter++;
		}
		if(bCalculatQ)
		{
			status = 0;
			Vlr    = 0;
			dvdl   = 0;
			ThreedOrThreedc = ir->ewald_geometry;
			ONE_4pi_eps = ONE_4PI_EPS0/fr->epsilon_r;
			/* 3DC: the constant external field is obtained from the total
			 * dipole moment of the bulk charges along z.
			 */
			if(ir->ewald_geometry == eewg3DC)
			{
				int index;
				real ThreeDCZtemp1 = 0;
				if (DOMAINDECOMP(cr))
				{
					/* [parallel] sum only local bulk atoms, then reduce. */
					int *gatindex = cr->dd->gatindex;
					for(index=0;index<md->homenr;index++)
					{
						if (!gcd_is_electrode_atom(gatindex[index]))
							ThreeDCZtemp1 += x[index][ZZ]*md->chargeA[index];
					}
					gmx_sum(1, &ThreeDCZtemp1, cr);
				}
				else
				{
					for(index=0;index<md->homenr;index++)
					{
						if (!gcd_is_electrode_atom(index))
							ThreeDCZtemp1 += x[index][ZZ]*md->chargeA[index];
					}
				}
				ElectricField = 4*M_PI*ONE_4pi_eps/(box[XX][XX]*box[YY][YY]*box[ZZ][ZZ])*ThreeDCZtemp1*ENM2DEBYE*DEBYE2ENM;;
			}
			/* Clear the electrode charges before the PME solve. This is the
			 * ONLY place where the electrode charges may be cleared: it happens
			 * in the electrode-charge solve frame (bCalculatQ), so the PME call
			 * below builds the potential at the electrode sites from the bulk
			 * charges only. The induced charges are recomputed and restored to
			 * md->chargeA right after the solve.
			 * Electrode atoms are identified through gcd_is_electrode_atom()
			 * (the electrode-record index is not the atom index).
			 */
			if (DOMAINDECOMP(cr))
			{
				int *gatindex = cr->dd->gatindex;
				int l, g;
				for (l = 0; l < md->homenr; l++)
				{
					g = gatindex[l];
					if (gcd_is_electrode_atom(g))
					{
						md->chargeA[l] = 0.0;
					}
				}
			}
			else
			{
				for(index=0;index<md->homenr;index++)
				{
					if (gcd_is_electrode_atom(index))
					{
						md->chargeA[index] = 0.0;
					}
				}
			}
			
			switch (fr->eeltype)
			{
				case eelPME:
				case eelPMESWITCH:
				case eelPMEUSER:
				case eelPMEUSERSWITCH:
				case eelP3M_AD:
					if (cr->duty & DUTY_PME)
					{
						assert(fr->n_tpi >= 0);
						if (fr->n_tpi == 0 || (flags & GMX_FORCE_STATECHANGED))
						{
							pme_flags = GMX_PME_SPREAD_Q | GMX_PME_SOLVE | (1<<12);			// (1<<12) is a temporary flag for getting charge on electrode, maybe we need to define it formally in constant.h.
							pme_flags |= GMX_PME_CALC_POT;
							wallcycle_start(wcycle, ewcPMEMESH);
							status = gmx_pme_do(fr->pmedata,
												md->start, md->homenr - fr->n_tpi,
												x, fr->f_novirsum,
												md->chargeA, md->chargeB,
												bSB ? boxs : box, cr,
												DOMAINDECOMP(cr) ? dd_pme_maxshift_x(cr->dd) : 0,
												DOMAINDECOMP(cr) ? dd_pme_maxshift_y(cr->dd) : 0,
												nrnb, wcycle,
												fr->vir_el_recip, fr->ewaldcoeff,
												&Vlr, lambda[efptCOUL], &dvdl,
												pme_flags);
							*cycles_pme = wallcycle_stop(wcycle, ewcPMEMESH);

						}
					}
					break;
				case eelEWALD:
					printf("For Constant Potential Method, Only PME is supported by now. I am SORRY FOR THAT! ");
					exit(0);
					break;
				default:
					gmx_fatal(FARGS, "No such electrostatics method implemented %s",
							  eel_names[fr->eeltype]);
			}	
			
			/* Store the freshly solved electrode charges and accumulate them
			 * for the running average. Under DD only the local electrode atoms
			 * are available, so gather the full array across all ranks first.
			 */
			if (DOMAINDECOMP(cr))
			{
				int *gatindex = cr->dd->gatindex;
				int l, g, rec;
				for (g = 0; g < NelectrodeAtom; g++)
				{
					ElectrodeQ[g] = 0.0;
				}
				for (l = 0; l < md->homenr; l++)
				{
					g   = gatindex[l];
					rec = gcd_record_of_atom(g);
					if (rec >= 0)
					{
						ElectrodeQ[rec] = md->chargeA[l];
					}
				}
				gmx_sum(NelectrodeAtom, ElectrodeQ, cr);
				for (g = 0; g < NelectrodeAtom; g++)
				{
					ElectrodeQ_avg[g] += ElectrodeQ[g];
				}
				for (l = 0; l < md->homenr; l++)
				{
					g = gatindex[l];
					if (gcd_is_electrode_atom(g))
					{
						md->chargeA[l] = 0.0;
					}
				}
			}
			else
			{
				int rec, a;
				for(rec=0;rec<NelectrodeAtom;rec++)
				{
					a = gcd_atom_of_record(rec);
					if (a < 0)
					{
						ElectrodeQ[rec] = 0.0;
						continue;
					}
					ElectrodeQ[rec] = md->chargeA[a];
					//ElectrodeQ_avg is to mean ElectrodeQ
					ElectrodeQ_avg[rec] += ElectrodeQ[rec];
					md->chargeA[a] = 0;
				}
			}
			bCalculatQ = 0;
		}
		
		/* Layer-charge accumulation state.
		 * [parallel] Thread-local per-rank state (original shared declarations
		 * kept for reference):
		 *   static double Qlow=0.0, Qupper=0.0, Qlow1=0.0, Qupper1=0.0;
		 *   static int bOutQ=0, OutQcount=0;
		 *   static double *QlowLayer, *QupperLayer;
		 *   static int Nlayer=36, eachLayer=0;
		 *   static int bFirstInitQLayer=1;
		 *   static int ncountCalQ=0;
		 */
		static GMX_GCD_THREAD_LOCAL double Qlow = 0.0, Qupper = 0.0, Qlow1 =0.0, Qupper1 =0.0;
		static GMX_GCD_THREAD_LOCAL int bOutQ = 0, OutQcount = 0;
		
		static GMX_GCD_THREAD_LOCAL double *QlowLayer, *QupperLayer;
		static GMX_GCD_THREAD_LOCAL int    Nlayer = 36, eachLayer = 0;	
		double 		  tempQlow, tempQup;
		static GMX_GCD_THREAD_LOCAL int    bFirstInitQLayer=1;
		int 		  index2;
		static GMX_GCD_THREAD_LOCAL int    ncountCalQ = 0;
		FILE 		  *QlayerOut=NULL;
		if(bFirstInitQLayer==1)
		{
			eachLayer = NelectrodeAtom/Nlayer;
			QlowLayer = calloc(Nlayer/2, sizeof(double));
			QupperLayer = calloc(Nlayer/2, sizeof(double));
			bFirstInitQLayer = 0;
		}
		

		/* Layer-charge diagnostics: sum the charges over the outer and inner
		 * halves of the two electrodes (positive electrode first, negative
		 * electrode in the second half of the array).
		 */
		for(index=0;index<NelectrodeAtomOuter;index++)
		{
			Qlow   = Qlow   + ElectrodeQ[index];
			Qupper = Qupper + ElectrodeQ[index+NelectrodeAtom/2];
		}
		for(index=0;index<NelectrodeAtomInner;index++)
		{
			Qlow1   = Qlow1   + ElectrodeQ[NelectrodeAtomOuter+index];
			Qupper1 = Qupper1 + ElectrodeQ[NelectrodeAtomOuter+NelectrodeAtom/2+index];
		}
		
		OutQcount++;
			
		if(OutQcount == OutQfreq)
		{
			bOutQ = 1;
			OutQcount = 0;
		}
		
		if(bOutQ)
		{

			//printf("%f	%f	%f	%f\n",Qupper/OutQfreq,Qupper1/OutQfreq,Qlow/OutQfreq,Qlow1/OutQfreq);
			Qupper = 0.0;
			Qlow   = 0.0;
			Qupper1= 0.0;
			Qlow1  = 0.0;
			/* [parallel] Only the master rank writes the per-electrode charges,
			 * otherwise every rank would print the same line. */
			if (MASTER(cr))
			{
				/* [config] Write the time-averaged charge of every electrode
				 * site in one line to the configured charge file instead of
				 * stdout (falls back to stdout if the file could not be
				 * opened). Original printf version kept for reference:
				 *   for(index...) printf("%f\t", ElectrodeQ_avg[index]/OutQfreq);
				 *   printf("\n");
				 */
				FILE *fq = (GCDChargeOut != NULL) ? GCDChargeOut : stdout;
				// output the time-averaged charge of every electrode site in one line
				for(index=0;index<NelectrodeAtom;index++)
				{
					fprintf(fq, "%f\t",ElectrodeQ_avg[index]/OutQfreq);
				}
				fprintf(fq, "\n");
				fflush(fq);
			}
			/* Reset the accumulator on every rank. */
			for(index=0;index<NelectrodeAtom;index++)
			{
				ElectrodeQ_avg[index] = 0.0;
			}
			bOutQ   = 0;
		}

		/* Restore the electrode charges so that the force calculation below
		 * uses the charges that were just solved.
		 *
		 * [parallel][fix] Under DD we must write ALL local atoms, not only the
		 * home atoms: the Verlet non-bonded kernel reads mdatoms->chargeA for
		 * the communicated (halo) atoms as well, and those copies are otherwise
		 * never updated with the solved electrode charges. If the halo copies
		 * keep the initial (neutral) charge, the real-space Coulomb energy of
		 * the electrode (self / electrode-electrode term) disappears under DD
		 * even though the charge solve itself is correct.
		 *   md->nr      = number of local atoms (home + communicated)
		 *   gatindex[l] = global atom index of local atom l (valid for [0,nr))
		 * Original home-only loop kept for reference:
		 *   for (l = 0; l < md->homenr; l++)
		 */
		if (DOMAINDECOMP(cr))
		{
			int *gatindex = cr->dd->gatindex;
			int l, g, rec;
			for (l = 0; l < md->nr; l++)
			{
				g   = gatindex[l];
				rec = gcd_record_of_atom(g);
				if (rec >= 0)
				{
					md->chargeA[l] = ElectrodeQ[rec];
				}
			}
		}
		else
		{
			int rec, a;
			for(rec=0;rec<NelectrodeAtom;rec++)
			{
				a = gcd_atom_of_record(rec);
				if (a >= 0)
				{
					md->chargeA[a] = ElectrodeQ[rec];
				}
			}
		}
		
		if(ir->ewald_geometry == eewg3DC)
		{
			//printf("here i am in 3dc~,start = %d, homenr = %d\n",md->start,md->homenr);
			int index;
			real ThreeDCZtemp = 0;
			if (DOMAINDECOMP(cr))
			{
				for(index=0;index<md->homenr;index++)
				{
					ThreeDCZtemp += x[index][ZZ]*md->chargeA[index];
				}
				gmx_sum(1, &ThreeDCZtemp, cr);
			}
			else
			{
				for(index=md->start;index<md->homenr;index++)
				{
					ThreeDCZtemp += x[index][ZZ]*md->chargeA[index];
				}
			}
			//printf("previous mu_totZZ = %f, now is %f\n",mu_tot[0][ZZ],ThreeDCZtemp*ENM2DEBYE);
			/* Update the total dipole moment used by the 3DC correction. */
			mu_tot[0][ZZ] = ThreeDCZtemp*ENM2DEBYE;
		}
		
        if (fr->bEwald)
        {
            Vcorr = 0;
            dvdl  = 0;

            /* With the Verlet scheme exclusion forces are calculated
             * in the non-bonded kernel.
             */
            /* The TPI molecule does not have exclusions with the rest
             * of the system and no intra-molecular PME grid contributions
             * will be calculated in gmx_pme_calc_energy.
             */
            if ((ir->cutoff_scheme == ecutsGROUP && fr->n_tpi == 0) ||
                ir->ewald_geometry != eewg3D ||
                ir->epsilon_surface != 0)
            {
                int nthreads, t;

                wallcycle_sub_start(wcycle, ewcsEWALD_CORRECTION);

                if (fr->n_tpi > 0)
                {
                    gmx_fatal(FARGS, "TPI with PME currently only works in a 3D geometry with tin-foil boundary conditions");
                }

                nthreads = gmx_omp_nthreads_get(emntBonded);
#pragma omp parallel for num_threads(nthreads) schedule(static)
                for (t = 0; t < nthreads; t++)
                {
                    int     s, e, i;
                    rvec   *fnv;
                    tensor *vir;
                    real   *Vcorrt, *dvdlt;
                    if (t == 0)
                    {
                        fnv    = fr->f_novirsum;
                        vir    = &fr->vir_el_recip;
                        Vcorrt = &Vcorr;
                        dvdlt  = &dvdl;
                    }
                    else
                    {
                        fnv    = fr->f_t[t].f;
                        vir    = &fr->f_t[t].vir;
                        Vcorrt = &fr->f_t[t].Vcorr;
                        dvdlt  = &fr->f_t[t].dvdl[efptCOUL];
                        for (i = 0; i < fr->natoms_force; i++)
                        {
                            clear_rvec(fnv[i]);
                        }
                        clear_mat(*vir);
                    }
                    *dvdlt  = 0;
                    *Vcorrt =
                        ewald_LRcorrection(fplog,
                                           fr->excl_load[t], fr->excl_load[t+1],
                                           cr, t, fr,
                                           md->chargeA,
                                           md->nChargePerturbed ? md->chargeB : NULL,
                                           ir->cutoff_scheme != ecutsVERLET,
                                           excl, x, bSB ? boxs : box, mu_tot,
                                           ir->ewald_geometry,
                                           ir->epsilon_surface,
                                           fnv, *vir,
                                           lambda[efptCOUL], dvdlt);
                }
                if (nthreads > 1)
                {
                    reduce_thread_forces(fr->natoms_force, fr->f_novirsum,
                                         fr->vir_el_recip,
                                         &Vcorr, efptCOUL, &dvdl,
                                         nthreads, fr->f_t);
                }

                wallcycle_sub_stop(wcycle, ewcsEWALD_CORRECTION);
            }

            if (fr->n_tpi == 0)
            {
                Vcorr += ewald_charge_correction(cr, fr, lambda[efptCOUL], box,
                                                 &dvdl, fr->vir_el_recip);
            }

            PRINT_SEPDVDL("Ewald excl./charge/dip. corr.", Vcorr, dvdl);
            enerd->dvdl_lin[efptCOUL] += dvdl;
        }

     
		status = 0;
        Vlr    = 0;
        dvdl   = 0;
		pme_flags = 0; // clear pme_flags.
        switch (fr->eeltype)
        {
            case eelPME:
            case eelPMESWITCH:
            case eelPMEUSER:
            case eelPMEUSERSWITCH:
            case eelP3M_AD:
                if (cr->duty & DUTY_PME)
                {
                    assert(fr->n_tpi >= 0);
                    if (fr->n_tpi == 0 || (flags & GMX_FORCE_STATECHANGED))
                    {
                        pme_flags = GMX_PME_SPREAD_Q | GMX_PME_SOLVE;
                        if (flags & GMX_FORCE_FORCES)
                        {
                            pme_flags |= GMX_PME_CALC_F;
                        }
                        if (flags & (GMX_FORCE_VIRIAL | GMX_FORCE_ENERGY))
                        {
                            pme_flags |= GMX_PME_CALC_ENER_VIR;
                        }
                        if (fr->n_tpi > 0)
                        {
                            /* We don't calculate f, but we do want the potential */
                            pme_flags |= GMX_PME_CALC_POT;
                        }
                        wallcycle_start(wcycle, ewcPMEMESH);
                        status = gmx_pme_do(fr->pmedata,
                                            md->start, md->homenr - fr->n_tpi,
                                            x, fr->f_novirsum,
                                            md->chargeA, md->chargeB,
                                            bSB ? boxs : box, cr,
                                            DOMAINDECOMP(cr) ? dd_pme_maxshift_x(cr->dd) : 0,
                                            DOMAINDECOMP(cr) ? dd_pme_maxshift_y(cr->dd) : 0,
                                            nrnb, wcycle,
                                            fr->vir_el_recip, fr->ewaldcoeff,
                                            &Vlr, lambda[efptCOUL], &dvdl,
                                            pme_flags);
                        *cycles_pme = wallcycle_stop(wcycle, ewcPMEMESH);

                        /* We should try to do as little computation after
                         * this as possible, because parallel PME synchronizes
                         * the nodes, so we want all load imbalance of the rest
                         * of the force calculation to be before the PME call.
                         * DD load balancing is done on the whole time of
                         * the force call (without PME).
                         */
                    }
                    if (fr->n_tpi > 0)
                    {
                        /* Determine the PME grid energy of the test molecule
                         * with the PME grid potential of the other charges.
                         */
                        gmx_pme_calc_energy(fr->pmedata, fr->n_tpi,
                                            x + md->homenr - fr->n_tpi,
                                            md->chargeA + md->homenr - fr->n_tpi,
                                            &Vlr);
                    }
                    PRINT_SEPDVDL("PME mesh", Vlr, dvdl);
                }
                break;
            case eelEWALD:
                Vlr = do_ewald(fplog, FALSE, ir, x, fr->f_novirsum,
                               md->chargeA, md->chargeB,
                               box_size, cr, md->homenr,
                               fr->vir_el_recip, fr->ewaldcoeff,
                               lambda[efptCOUL], &dvdl, fr->ewald_table);
                PRINT_SEPDVDL("Ewald long-range", Vlr, dvdl);
                break;
            default:
                gmx_fatal(FARGS, "No such electrostatics method implemented %s",
                          eel_names[fr->eeltype]);
        }
		/* clear chargeA on electrode */
		/* NOTE: this clearing is intentionally disabled (it used to run after
		 * the force PME call, i.e. on every step).
		 *
		 * The electrode charges must persist in md->chargeA between two
		 * electrode-charge updates: every step the non-bonded and PME force
		 * calculations need the current electrode charges, and they are only
		 * re-solved every CalcQfreq steps. Clearing them here would make the
		 * electrode atoms effectively neutral during the frames between two
		 * solves, which is physically wrong.
		 *
		 * The correct behaviour is:
		 *   - clear the electrode charges only inside the bCalculatQ branch,
		 *     right before the bCalcQ PME solve (see above);
		 *   - after the solve, keep the solved charges in md->chargeA (the
		 *     ElectrodeQ restore loop runs on every step).
		 * This loop is therefore commented out.
		 */
		// for(index=0;index<NelectrodeAtom;index++)
		// {
		// 	md->chargeA[index] = 0;
		// }
		
        if (status != 0)
        {
            gmx_fatal(FARGS, "Error %d in long range electrostatics routine %s",
                      status, EELTYPE(fr->eeltype));
        }
        /* Note that with separate PME nodes we get the real energies later */
        enerd->dvdl_lin[efptCOUL] += dvdl;
        enerd->term[F_COUL_RECIP]  = Vlr + Vcorr;
        if (debug)
        {
            fprintf(debug, "Vlr = %g, Vcorr = %g, Vlr_corr = %g\n",
                    Vlr, Vcorr, enerd->term[F_COUL_RECIP]);
            pr_rvecs(debug, 0, "vir_el_recip after corr", fr->vir_el_recip, DIM);
            pr_rvecs(debug, 0, "fshift after LR Corrections", fr->fshift, SHIFTS);
        }
    }
    else
    {
        if (EEL_RF(fr->eeltype))
        {
            /* With the Verlet scheme exclusion forces are calculated
             * in the non-bonded kernel.
             */
            if (ir->cutoff_scheme != ecutsVERLET && fr->eeltype != eelRF_NEC)
            {
                dvdl                   = 0;
                enerd->term[F_RF_EXCL] =
                    RF_excl_correction(fplog, fr, graph, md, excl, x, f,
                                       fr->fshift, &pbc, lambda[efptCOUL], &dvdl);
            }

            enerd->dvdl_lin[efptCOUL] += dvdl;
            PRINT_SEPDVDL("RF exclusion correction",
                          enerd->term[F_RF_EXCL], dvdl);
        }
    }
    where();
    debug_gmx();

    if (debug)
    {
        print_nrnb(debug, nrnb);
    }
    debug_gmx();

#ifdef GMX_MPI
    if (TAKETIME)
    {
        t2 = MPI_Wtime();
        MPI_Barrier(cr->mpi_comm_mygroup);
        t3          = MPI_Wtime();
        fr->t_wait += t3-t2;
        if (fr->timesteps == 11)
        {
            fprintf(stderr, "* PP load balancing info: node %d, step %s, rel wait time=%3.0f%% , load string value: %7.2f\n",
                    cr->nodeid, gmx_step_str(fr->timesteps, buf),
                    100*fr->t_wait/(fr->t_wait+fr->t_fnbf),
                    (fr->t_fnbf+fr->t_wait)/fr->t_fnbf);
        }
        fr->timesteps++;
    }
#endif

    if (debug)
    {
        pr_rvecs(debug, 0, "fshift after bondeds", fr->fshift, SHIFTS);
    }

    GMX_MPE_LOG(ev_force_finish);

}

void init_enerdata(int ngener, int n_lambda, gmx_enerdata_t *enerd)
{
    int i, n2;

    for (i = 0; i < F_NRE; i++)
    {
        enerd->term[i]         = 0;
        enerd->foreign_term[i] = 0;
    }


    for (i = 0; i < efptNR; i++)
    {
        enerd->dvdl_lin[i]     = 0;
        enerd->dvdl_nonlin[i]  = 0;
    }

    n2 = ngener*ngener;
    if (debug)
    {
        fprintf(debug, "Creating %d sized group matrix for energies\n", n2);
    }
    enerd->grpp.nener         = n2;
    enerd->foreign_grpp.nener = n2;
    for (i = 0; (i < egNR); i++)
    {
        snew(enerd->grpp.ener[i], n2);
        snew(enerd->foreign_grpp.ener[i], n2);
    }

    if (n_lambda)
    {
        enerd->n_lambda = 1 + n_lambda;
        snew(enerd->enerpart_lambda, enerd->n_lambda);
    }
    else
    {
        enerd->n_lambda = 0;
    }
}

void destroy_enerdata(gmx_enerdata_t *enerd)
{
    int i;

    for (i = 0; (i < egNR); i++)
    {
        sfree(enerd->grpp.ener[i]);
    }

    for (i = 0; (i < egNR); i++)
    {
        sfree(enerd->foreign_grpp.ener[i]);
    }

    if (enerd->n_lambda)
    {
        sfree(enerd->enerpart_lambda);
    }
}

static real sum_v(int n, real v[])
{
    real t;
    int  i;

    t = 0.0;
    for (i = 0; (i < n); i++)
    {
        t = t + v[i];
    }

    return t;
}

void sum_epot(t_grpopts *opts, gmx_grppairener_t *grpp, real *epot)
{
    int i;

    /* Accumulate energies */
    epot[F_COUL_SR]  = sum_v(grpp->nener, grpp->ener[egCOULSR]);
    epot[F_LJ]       = sum_v(grpp->nener, grpp->ener[egLJSR]);
    epot[F_LJ14]     = sum_v(grpp->nener, grpp->ener[egLJ14]);
    epot[F_COUL14]   = sum_v(grpp->nener, grpp->ener[egCOUL14]);
    epot[F_COUL_LR]  = sum_v(grpp->nener, grpp->ener[egCOULLR]);
    epot[F_LJ_LR]    = sum_v(grpp->nener, grpp->ener[egLJLR]);
    /* We have already added 1-2,1-3, and 1-4 terms to F_GBPOL */
    epot[F_GBPOL]   += sum_v(grpp->nener, grpp->ener[egGB]);

/* lattice part of LR doesnt belong to any group
 * and has been added earlier
 */
    epot[F_BHAM]     = sum_v(grpp->nener, grpp->ener[egBHAMSR]);
    epot[F_BHAM_LR]  = sum_v(grpp->nener, grpp->ener[egBHAMLR]);

    epot[F_EPOT] = 0;
    for (i = 0; (i < F_EPOT); i++)
    {
        if (i != F_DISRESVIOL && i != F_ORIRESDEV)
        {
            epot[F_EPOT] += epot[i];
        }
    }
}

void sum_dhdl(gmx_enerdata_t *enerd, real *lambda, t_lambda *fepvals)
{
    int    i, j, index;
    double dlam;

    enerd->dvdl_lin[efptVDW] += enerd->term[F_DVDL_VDW];  /* include dispersion correction */
    enerd->term[F_DVDL]       = 0.0;
    for (i = 0; i < efptNR; i++)
    {
        if (fepvals->separate_dvdl[i])
        {
            /* could this be done more readably/compactly? */
            switch (i)
            {
                case (efptMASS):
                    index = F_DKDL;
                    break;
                case (efptCOUL):
                    index = F_DVDL_COUL;
                    break;
                case (efptVDW):
                    index = F_DVDL_VDW;
                    break;
                case (efptBONDED):
                    index = F_DVDL_BONDED;
                    break;
                case (efptRESTRAINT):
                    index = F_DVDL_RESTRAINT;
                    break;
                default:
                    index = F_DVDL;
                    break;
            }
            enerd->term[index] = enerd->dvdl_lin[i] + enerd->dvdl_nonlin[i];
            if (debug)
            {
                fprintf(debug, "dvdl-%s[%2d]: %f: non-linear %f + linear %f\n",
                        efpt_names[i], i, enerd->term[index], enerd->dvdl_nonlin[i], enerd->dvdl_lin[i]);
            }
        }
        else
        {
            enerd->term[F_DVDL] += enerd->dvdl_lin[i] + enerd->dvdl_nonlin[i];
            if (debug)
            {
                fprintf(debug, "dvd-%sl[%2d]: %f: non-linear %f + linear %f\n",
                        efpt_names[0], i, enerd->term[F_DVDL], enerd->dvdl_nonlin[i], enerd->dvdl_lin[i]);
            }
        }
    }

    /* Notes on the foreign lambda free energy difference evaluation:
     * Adding the potential and ekin terms that depend linearly on lambda
     * as delta lam * dvdl to the energy differences is exact.
     * For the constraints this is not exact, but we have no other option
     * without literally changing the lengths and reevaluating the energies at each step.
     * (try to remedy this post 4.6 - MRS)
     * For the non-bonded LR term we assume that the soft-core (if present)
     * no longer affects the energy beyond the short-range cut-off,
     * which is a very good approximation (except for exotic settings).
     * (investigate how to overcome this post 4.6 - MRS)
     */
    if (fepvals->separate_dvdl[efptBONDED])
    {
        enerd->term[F_DVDL_BONDED] += enerd->term[F_DVDL_CONSTR];
    }
    else
    {
        enerd->term[F_DVDL] += enerd->term[F_DVDL_CONSTR];
    }
    enerd->term[F_DVDL_CONSTR] = 0;

    for (i = 0; i < fepvals->n_lambda; i++)
    {                                         /* note we are iterating over fepvals here!
                                                 For the current lam, dlam = 0 automatically,
                                                 so we don't need to add anything to the
                                                 enerd->enerpart_lambda[0] */

        /* we don't need to worry about dvdl_lin contributions to dE at
           current lambda, because the contributions to the current
           lambda are automatically zeroed */

        for (j = 0; j < efptNR; j++)
        {
            /* Note that this loop is over all dhdl components, not just the separated ones */
            dlam = (fepvals->all_lambda[j][i]-lambda[j]);
            enerd->enerpart_lambda[i+1] += dlam*enerd->dvdl_lin[j];
            if (debug)
            {
                fprintf(debug, "enerdiff lam %g: (%15s), non-linear %f linear %f*%f\n",
                        fepvals->all_lambda[j][i], efpt_names[j],
                        (enerd->enerpart_lambda[i+1] - enerd->enerpart_lambda[0]),
                        dlam, enerd->dvdl_lin[j]);
            }
        }
    }
}


void reset_foreign_enerdata(gmx_enerdata_t *enerd)
{
    int  i, j;

    /* First reset all foreign energy components.  Foreign energies always called on
       neighbor search steps */
    for (i = 0; (i < egNR); i++)
    {
        for (j = 0; (j < enerd->grpp.nener); j++)
        {
            enerd->foreign_grpp.ener[i][j] = 0.0;
        }
    }

    /* potential energy components */
    for (i = 0; (i <= F_EPOT); i++)
    {
        enerd->foreign_term[i] = 0.0;
    }
}

void reset_enerdata(t_grpopts *opts,
                    t_forcerec *fr, gmx_bool bNS,
                    gmx_enerdata_t *enerd,
                    gmx_bool bMaster)
{
    gmx_bool bKeepLR;
    int      i, j;

    /* First reset all energy components, except for the long range terms
     * on the master at non neighbor search steps, since the long range
     * terms have already been summed at the last neighbor search step.
     */
    bKeepLR = (fr->bTwinRange && !bNS);
    for (i = 0; (i < egNR); i++)
    {
        if (!(bKeepLR && bMaster && (i == egCOULLR || i == egLJLR)))
        {
            for (j = 0; (j < enerd->grpp.nener); j++)
            {
                enerd->grpp.ener[i][j] = 0.0;
            }
        }
    }
    for (i = 0; i < efptNR; i++)
    {
        enerd->dvdl_lin[i]    = 0.0;
        enerd->dvdl_nonlin[i] = 0.0;
    }

    /* Normal potential energy components */
    for (i = 0; (i <= F_EPOT); i++)
    {
        enerd->term[i] = 0.0;
    }
    /* Initialize the dVdlambda term with the long range contribution */
    /* Initialize the dvdl term with the long range contribution */
    enerd->term[F_DVDL]            = 0.0;
    enerd->term[F_DVDL_COUL]       = 0.0;
    enerd->term[F_DVDL_VDW]        = 0.0;
    enerd->term[F_DVDL_BONDED]     = 0.0;
    enerd->term[F_DVDL_RESTRAINT]  = 0.0;
    enerd->term[F_DKDL]            = 0.0;
    if (enerd->n_lambda > 0)
    {
        for (i = 0; i < enerd->n_lambda; i++)
        {
            enerd->enerpart_lambda[i] = 0.0;
        }
    }
    /* reset foreign energy data - separate function since we also call it elsewhere */
    reset_foreign_enerdata(enerd);
}
