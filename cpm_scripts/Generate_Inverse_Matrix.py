import numpy as np
import os
import sys

def auto_invert_matrix(input_file, output_file=None, use_pinv=False, full_txt=False,
                       build_m=False, build_m1=False, npos=None):
    """
    Automatically read a square-matrix binary file (float32), invert it, and save the result.

    Arguments:
        input_file  : path to the input file
        output_file : output binary file path (optional)
        use_pinv    : if True, use the pseudoinverse
        full_txt    : if True, force full txt output (even if large)
        build_m     : if True, treat the input as A, build the M matrix (N+2)x(N+2) from the paper and invert it
        build_m1    : if True, build the N+1 matrix (only constrains the total charge to zero) and invert it
        npos        : number of positive-electrode atoms (needed only when build_m=True; if None, N//2 is used)
    """
    # 1. Read and determine the dimension
    file_size = os.path.getsize(input_file)
    if file_size % 4 != 0:
        raise ValueError(f"File size {file_size} bytes is not a multiple of 4.")
    total_floats = file_size // 4
    N = int(np.sqrt(total_floats))
    if N * N != total_floats:
        raise ValueError(f"Total data count {total_floats} is not a perfect square.")
    print(f"Detected matrix dimension: {N} x {N}")

    # Read the original matrix
    A = np.fromfile(input_file, dtype=np.float32).reshape(N, N)
    print(f"Read complete, matrix shape: {A.shape}")

    # 2. Invert (according to mode)
    if build_m and build_m1:
        raise ValueError("Cannot specify both --full-m and --build-m1; please choose one mode.")

    if not (build_m or build_m1):
        # Normal mode: directly invert A
        print("Normal mode: directly inverting the matrix...")
        if use_pinv:
            inv_mat = np.linalg.pinv(A)
        else:
            inv_mat = np.linalg.inv(A)
        shape_desc = f"{inv_mat.shape}"
        suffix = "_inv"
    elif build_m1:
        # N+1 mode: only constrains the total charge to zero
        print("N+1 mode: building M = [[A, -1], [1^T, 0]] and inverting...")
        # D is a 1 x N all-ones vector
        D = np.ones((1, N), dtype=np.float32)
        E = -D.T                     # N x 1
        top = np.hstack([A, E])      # (N, N+1)
        bottom = np.hstack([D, np.zeros((1, 1), dtype=np.float32)])  # (1, N+1)
        M = np.vstack([top, bottom]) # (N+1, N+1)
        print(f"M matrix built, shape: {M.shape}")
        if use_pinv:
            inv_mat = np.linalg.pinv(M)
        else:
            inv_mat = np.linalg.inv(M)
        shape_desc = f"{inv_mat.shape} (N+1 x N+1)"
        suffix = "_M1_inv"
    else:  # build_m
        # N+2 mode (original): constrains positive- and negative-electrode charges separately
        print("N+2 mode: building M = [[A, -D^T], [D, 0]] and inverting...")
        if npos is None:
            npos = N // 2
            print(f"No positive-electrode atom count given, defaulting to N/2 = {npos}")
        else:
            npos = int(npos)
        nneg = N - npos
        if npos < 0 or nneg < 0:
            raise ValueError("Invalid npos; it should be between 0 and N.")
        print(f"Positive-electrode atoms: {npos}, negative-electrode atoms: {nneg}")

        D = np.zeros((2, N), dtype=np.float32)
        D[0, :npos] = 1.0
        D[1, npos:] = 1.0
        E = -D.T
        top = np.hstack([A, E])
        bottom = np.hstack([D, np.zeros((2, 2), dtype=np.float32)])
        M = np.vstack([top, bottom])
        print(f"M matrix built, shape: {M.shape}")
        if use_pinv:
            inv_mat = np.linalg.pinv(M)
        else:
            inv_mat = np.linalg.inv(M)
        shape_desc = f"{inv_mat.shape} (N+2 x N+2)"
        suffix = "_M2_inv"

    print("Inversion done.")

    # 3. Save binary
    if output_file is None:
        base, ext = os.path.splitext(input_file)
        output_file = base + suffix + ext
    inv_mat.astype(np.float32).tofile(output_file)
    print(f"Binary inverse matrix saved to: {output_file}")
    print(f"File size: {os.path.getsize(output_file)} bytes")

    # 4. Save text copy
    txt_file = os.path.splitext(output_file)[0] + ".txt"
    print(f"Generating text copy: {txt_file} ...")

    rows_to_write = inv_mat.shape[0]
    if not full_txt and rows_to_write > 1000:
        max_rows = 1000
        truncated = True
    else:
        max_rows = rows_to_write
        truncated = False

    with open(txt_file, 'w') as f:
        f.write(f"=== Inverse of {input_file} ===\n")
        f.write(f"Shape: {inv_mat.shape}\n")
        if build_m1:
            f.write(f"Mode: N+1 constraint (total charge = 0), N={N}\n")
        elif build_m:
            f.write(f"Mode: N+2 constraints (positive/negative charges fixed), N={N}, npos={npos}\n")
        else:
            f.write(f"Mode: direct inverse of A (no constraints)\n")
        if truncated:
            f.write(f"NOTE: Matrix is large, only first {max_rows} rows shown.\n")
            f.write("Full matrix can be obtained by using --full-txt option.\n")
        f.write("Matrix elements (row-major, each row on a line, space-separated):\n")
        for i in range(max_rows):
            row = inv_mat[i, :]
            line = " ".join([f"{val:.6f}" for val in row])
            f.write(line + "\n")
        if truncated:
            f.write(f"... (rows {max_rows} to {rows_to_write-1} omitted)\n")

    print(f"Text copy saved to: {txt_file}")
    if truncated:
        print(f"(Only the first {max_rows} rows were saved; use --full-txt to regenerate the full version)")


if __name__ == "__main__":
    print("=" * 60)
    print("Matrix inversion tool (supports normal, N+1 and N+2 modes)")
    print("=" * 60)
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Normal inversion: python matrix_invert.py <input_matrix.bin> [output.bin] [--pinv] [--full-txt]")
        print("  N+1 constraint (total charge = 0): python matrix_invert.py <input_A.bin> --build-m1 [output.bin] [--pinv] [--full-txt]")
        print("  N+2 constraints (positive/negative electrode charges fixed): python matrix_invert.py <input_A.bin> --build-m2 --npos <n_positive_atoms> [output.bin] [--pinv] [--full-txt]")
        print("  --pinv      use the pseudoinverse")
        print("  --full-txt  output the full text (by default truncated beyond 1000 rows)")
        print("  --build-m1  enable N+1 mode (only total charge constrained to zero)")
        print("  --build-m2  enable N+2 mode (constrains positive/negative electrode charges separately)")
        print("  --npos N    specify the number of positive-electrode atoms (only used with --build-m2; defaults to N//2 if not given)")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = None
    use_pinv = False
    full_txt = False
    build_m2 = False   # the original --full-m was renamed to --build-m2 for clarity
    build_m1 = False
    npos = None

    # Parse arguments
    i = 2
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--pinv":
            use_pinv = True
        elif arg == "--full-txt":
            full_txt = True
        elif arg == "--build-m1":
            build_m1 = True
        elif arg == "--build-m2":
            build_m2 = True
        elif arg == "--npos":
            i += 1
            if i >= len(sys.argv):
                print("Error: --npos requires an integer")
                sys.exit(1)
            npos = int(sys.argv[i])
        else:
            # assume it is the output file name
            output_file = arg
        i += 1

    # Mutual exclusion check
    if build_m1 and build_m2:
        print("Error: --build-m1 and --build-m2 cannot be used at the same time; please choose one mode.")
        sys.exit(1)

    # Call the processing function
    auto_invert_matrix(input_file, output_file, use_pinv, full_txt,
                       build_m=build_m2, build_m1=build_m1, npos=npos)