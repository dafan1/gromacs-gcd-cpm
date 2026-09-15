/*
 * g_gcd_electrode - analyse the raw GCD/CPM electrode dump written by
 *                   mdrun -cpmdump <prefix> (<prefix>.dump).
 *
 * The dump stores, per charge-solve step, the induced charge and the
 * electrode potential of every electrode record, plus the record polarity
 * (+1 positive electrode, -1 negative, 0 other).  This tool groups the
 * records by polarity, forms the total charge and current of each electrode,
 * and writes either the time series or the current autocorrelation.
 *
 * Usage:
 *   g_gcd_electrode -dump <prefix> [-o <outprefix>] [-reduce none|acf]
 *                   [-maxlag N]
 *
 * Output (<outprefix>.dat, default <dump>.electrode.dat):
 *   reduce=none: step time Q_pos Q_neg I_pos I_neg phi_pos phi_neg
 *   reduce=acf : lag(ps) C_pos C_neg C_tot
 *
 * The current is the finite difference of the electrode charge between
 * consecutive records, I = dQ/dt (e/ps).  For reduce=acf the autocorrelation
 * C(lag) = <I(t).I(t+lag)> is averaged over all time origins.
 */

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    long long step;
    double    time;
    double    qpos, qneg, phipos, phineg;
} gcd_erec_t;

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -dump <prefix> [-o <outprefix>] [-reduce none|acf] [-maxlag N]\n"
            "\n"
            "  -dump    prefix of the mdrun -cpmdump output (<prefix>.dump)\n"
            "  -o       output prefix [<prefix>.electrode]\n"
            "  -reduce  none (time series) or acf (current autocorrelation) [none]\n"
            "  -maxlag  maximum lag for acf [ntime/2]\n",
            prog);
}

int main(int argc, char *argv[])
{
    const char *dump = NULL;
    const char *oprefix = NULL;
    const char *reduce = "none";
    const char *binspec = NULL;
    int         gk = 0;
    int         maxlag = -1;
    int         i;

    char        fn[1024], outfn[1100], mfn[1200];
    FILE       *fp, *fo;
    char        magic[8];
    int         nrec, ncol;
    int        *recid = NULL, *grp = NULL;
    float      *pos = NULL;
    long        nrec_file, hdr, recsize, ntime;
    gcd_erec_t *rec = NULL;
    int         npos = 0, nneg = 0;
    double     *ipos = NULL, *ineg = NULL;
    double     *dt = NULL;

    for (i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-dump") == 0 && i + 1 < argc)      { dump = argv[++i]; }
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)    { oprefix = argv[++i]; }
        else if (strcmp(argv[i], "-reduce") == 0 && i + 1 < argc) { reduce = argv[++i]; }
        else if (strcmp(argv[i], "-bin") == 0 && i + 1 < argc)  { binspec = argv[++i]; }
        else if (strcmp(argv[i], "-gk") == 0)                   { gk = 1; }
        else if (strcmp(argv[i], "-maxlag") == 0 && i + 1 < argc) { maxlag = atoi(argv[++i]); }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            usage(argv[0]);
            return 0;
        }
        else
        {
            fprintf(stderr, "g_gcd_electrode: unknown option '%s'\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    if (dump == NULL)
    {
        usage(argv[0]);
        return 1;
    }
    if (oprefix == NULL)
    {
        static char buf[1024];
        snprintf(buf, sizeof(buf), "%s.electrode", dump);
        oprefix = buf;
    }

    snprintf(fn, sizeof(fn), "%s.dump", dump);
    fp = fopen(fn, "rb");
    if (fp == NULL)
    {
        fprintf(stderr, "g_gcd_electrode: cannot open '%s'\n", fn);
        return 1;
    }
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "GCDDUMP1", 8) != 0)
    {
        fprintf(stderr, "g_gcd_electrode: '%s' is not a GCDDUMP1 file\n", fn);
        fclose(fp);
        return 1;
    }
    if (fread(&nrec, sizeof(int), 1, fp) != 1 ||
        fread(&ncol, sizeof(int), 1, fp) != 1)
    {
        fprintf(stderr, "g_gcd_electrode: truncated header in '%s'\n", fn);
        fclose(fp);
        return 1;
    }
    recid = (int *)malloc(sizeof(int)*nrec);
    grp   = (int *)malloc(sizeof(int)*nrec);
    pos   = (float *)malloc(sizeof(float)*3*nrec);
    if (recid == NULL || grp == NULL || pos == NULL)
    {
        fprintf(stderr, "g_gcd_electrode: out of memory\n");
        fclose(fp);
        return 1;
    }
    if (fread(recid, sizeof(int), nrec, fp) != (size_t)nrec ||
        fread(grp,   sizeof(int), nrec, fp) != (size_t)nrec ||
        fread(pos,   sizeof(float), 3*nrec, fp) != (size_t)(3*nrec))
    {
        fprintf(stderr, "g_gcd_electrode: truncated record table in '%s'\n", fn);
        fclose(fp);
        return 1;
    }
    for (i = 0; i < nrec; i++)
    {
        if (grp[i] > 0)      npos++;
        else if (grp[i] < 0) nneg++;
    }

    /* optional positional binning (-bin axis:nbin:low:up) */
    int     baxis = -1, bnbin = 0;
    double  blo = 0.0, bhi = 0.0;
    double *binsum = NULL, *binsumpos = NULL, *binsumneg = NULL;
    long   *bincount = NULL;
    if (binspec != NULL)
    {
        char ax;
        if (sscanf(binspec, "%c:%d:%lf:%lf", &ax, &bnbin, &blo, &bhi) != 4 || bnbin <= 0)
        {
            fprintf(stderr, "g_gcd_electrode: bad -bin '%s' (want axis:nbin:low:up)\n",
                    binspec);
            return 1;
        }
        if (ax == 'x')      baxis = 0;
        else if (ax == 'y') baxis = 1;
        else if (ax == 'z') baxis = 2;
        else
        {
            fprintf(stderr, "g_gcd_electrode: -bin axis must be x/y/z\n");
            return 1;
        }
        binsum    = (double *)calloc(bnbin, sizeof(double));
        binsumpos = (double *)calloc(bnbin, sizeof(double));
        binsumneg = (double *)calloc(bnbin, sizeof(double));
        bincount  = (long *)calloc(bnbin, sizeof(long));
    }

    fseek(fp, 0, SEEK_END);
    nrec_file = ftell(fp);
    hdr       = 16 + 20L*nrec;
    recsize   = 16L + 4L*nrec*ncol;
    ntime     = (nrec_file - hdr)/recsize;
    if (ntime <= 0)
    {
        fprintf(stderr, "g_gcd_electrode: '%s' has no records\n", fn);
        fclose(fp);
        return 1;
    }
    rec = (gcd_erec_t *)malloc(sizeof(gcd_erec_t)*ntime);
    if (rec == NULL)
    {
        fprintf(stderr, "g_gcd_electrode: out of memory\n");
        fclose(fp);
        return 1;
    }

    for (i = 0; i < ntime; i++)
    {
        float *q = NULL, *phi = NULL;
        long   j;
        double qp = 0.0, qn = 0.0, pp = 0.0, pn = 0.0;
        int    np = 0, nn = 0;

        fseek(fp, hdr + (long)i*recsize, SEEK_SET);
        if (fread(&rec[i].step, sizeof(long long), 1, fp) != 1 ||
            fread(&rec[i].time, sizeof(double), 1, fp) != 1)
        {
            fprintf(stderr, "g_gcd_electrode: truncated record %d\n", i);
            fclose(fp);
            return 1;
        }
        q   = (float *)malloc(sizeof(float)*nrec);
        phi = (float *)malloc(sizeof(float)*nrec);
        if (q == NULL || phi == NULL)
        {
            fprintf(stderr, "g_gcd_electrode: out of memory\n");
            fclose(fp);
            return 1;
        }
        if (fread(q,   sizeof(float), nrec, fp) != (size_t)nrec ||
            fread(phi, sizeof(float), nrec, fp) != (size_t)nrec)
        {
            fprintf(stderr, "g_gcd_electrode: truncated record %d\n", i);
            fclose(fp);
            return 1;
        }
        for (j = 0; j < nrec; j++)
        {
            if (grp[j] > 0)      { qp += q[j]; pp += phi[j]; np++; }
            else if (grp[j] < 0) { qn += q[j]; pn += phi[j]; nn++; }
        }
        if (baxis >= 0)
        {
            for (j = 0; j < nrec; j++)
            {
                double c = pos[3*j + baxis];
                int    b;
                if (c < blo || c >= bhi)
                {
                    continue;
                }
                b = (int)((c - blo)*bnbin/(bhi - blo));
                if (b < 0 || b >= bnbin)
                {
                    continue;
                }
                binsum[b] += q[j];
                if (grp[j] > 0)      { binsumpos[b] += q[j]; }
                else if (grp[j] < 0) { binsumneg[b] += q[j]; }
                bincount[b]++;
            }
        }
        rec[i].qpos   = qp;
        rec[i].qneg   = qn;
        rec[i].phipos = (np > 0) ? pp/np : 0.0;
        rec[i].phineg = (nn > 0) ? pn/nn : 0.0;
        free(q);
        free(phi);
    }
    fclose(fp);

    /* per-step current I = dQ/dt (e/ps) */
    ipos = (double *)malloc(sizeof(double)*ntime);
    ineg = (double *)malloc(sizeof(double)*ntime);
    dt   = (double *)malloc(sizeof(double)*ntime);
    ipos[0] = ineg[0] = 0.0;
    dt[0]   = 0.0;
    for (i = 1; i < ntime; i++)
    {
        dt[i]   = rec[i].time - rec[i-1].time;
        ipos[i] = (dt[i] != 0.0) ? (rec[i].qpos - rec[i-1].qpos)/dt[i] : 0.0;
        ineg[i] = (dt[i] != 0.0) ? (rec[i].qneg - rec[i-1].qneg)/dt[i] : 0.0;
    }

    snprintf(outfn, sizeof(outfn), "%s.dat", oprefix);
    fo = fopen(outfn, "w");
    if (fo == NULL)
    {
        fprintf(stderr, "g_gcd_electrode: cannot write '%s'\n", outfn);
        return 1;
    }

    if (strcmp(reduce, "acf") == 0)
    {
        int    ml = (maxlag > 0) ? maxlag : (int)(ntime/2);
        int    lag;
        double dtr = (ntime > 1) ? dt[1] : 1.0;
        double accp = 0.0, accn = 0.0, acct = 0.0;
        if (ml < 1) ml = 1;
        fprintf(fo, "# g_gcd_electrode v1\n");
        fprintf(fo, "# value: current autocorrelation (e/ps)^2\n");
        fprintf(fo, "# groups: pos=%d neg=%d\n", npos, nneg);
        if (gk)
        {
            fprintf(fo, "# lag(ps) C_pos C_neg C_tot intC_pos intC_neg intC_tot\n");
        }
        else
        {
            fprintf(fo, "# lag(ps) C_pos C_neg C_tot\n");
        }
        for (lag = 0; lag < ml; lag++)
        {
            int    navail = (int)ntime - lag;
            double cp = 0.0, cn = 0.0, ct = 0.0;
            int    t;
            for (t = 0; t < navail; t++)
            {
                double a = ipos[t], b = ipos[t+lag];
                double c = ineg[t], d = ineg[t+lag];
                cp += a*b;
                cn += c*d;
                ct += (a + c)*(b + d);
            }
            if (navail > 0) { cp /= navail; cn /= navail; ct /= navail; }
            if (gk)
            {
                /* running Green-Kubo integral (conductivity prefactor applied
                 * externally): int = sum C(lag) * dt */
                accp += cp*dtr;
                accn += cn*dtr;
                acct += ct*dtr;
                fprintf(fo, "%.6g %.10g %.10g %.10g %.10g %.10g %.10g\n",
                        lag*dtr, cp, cn, ct, accp, accn, acct);
            }
            else
            {
                fprintf(fo, "%.6g %.10g %.10g %.10g\n", lag*dtr, cp, cn, ct);
            }
        }
    }
    else
    {
        fprintf(fo, "# g_gcd_electrode v1\n");
        fprintf(fo, "# groups: pos=%d neg=%d\n", npos, nneg);
        fprintf(fo, "# step time(ps) Q_pos(e) Q_neg(e) I_pos(e/ps) I_neg(e/ps) phi_pos(V) phi_neg(V)\n");
        for (i = 0; i < ntime; i++)
        {
            fprintf(fo, "%lld %.6g %.10g %.10g %.10g %.10g %.10g %.10g\n",
                    rec[i].step, rec[i].time,
                    rec[i].qpos, rec[i].qneg,
                    ipos[i], ineg[i],
                    rec[i].phipos, rec[i].phineg);
        }
    }
    fclose(fo);

    if (baxis >= 0)
    {
        char   bfn[1200];
        int    b;
        double dbin = (bhi - blo)/bnbin;
        FILE  *fb;
        snprintf(bfn, sizeof(bfn), "%s.bins.dat", oprefix);
        fb = fopen(bfn, "w");
        if (fb == NULL)
        {
            fprintf(stderr, "g_gcd_electrode: cannot write '%s'\n", bfn);
            return 1;
        }
        fprintf(fb, "# g_gcd_electrode bins (time-averaged electrode charge vs position)\n");
        fprintf(fb, "# axis: %c  nbin: %d  range: %g %g\n",
                "xyz"[baxis], bnbin, blo, bhi);
        fprintf(fb, "# coord(nm) nsite meanQ(e) meanQpos(e) meanQneg(e)\n");
        for (b = 0; b < bnbin; b++)
        {
            double coord = blo + (b + 0.5)*dbin;
            double mq = (ntime > 0) ? binsum[b]/ntime : 0.0;
            double mp = (ntime > 0) ? binsumpos[b]/ntime : 0.0;
            double mn = (ntime > 0) ? binsumneg[b]/ntime : 0.0;
            fprintf(fb, "%.6g %ld %.10g %.10g %.10g\n",
                    coord, bincount[b], mq, mp, mn);
        }
        fclose(fb);
        printf("g_gcd_electrode: wrote %s\n", bfn);
    }

    snprintf(mfn, sizeof(mfn), "%s.dat.meta", oprefix);
    fo = fopen(mfn, "w");
    if (fo != NULL)
    {
        fprintf(fo, "# g_gcd_electrode metadata\n");
        fprintf(fo, "dump = %s.dump\n", dump);
        fprintf(fo, "nrec = %d\n", nrec);
        fprintf(fo, "npos = %d\n", npos);
        fprintf(fo, "nneg = %d\n", nneg);
        fprintf(fo, "ntime = %ld\n", ntime);
        fprintf(fo, "reduce = %s\n", reduce);
        fclose(fo);
    }

    printf("g_gcd_electrode: wrote %s (%ld records, pos=%d neg=%d)\n",
           outfn, ntime, npos, nneg);

    free(recid); free(grp); free(rec);
    free(ipos); free(ineg); free(dt);
    return 0;
}
