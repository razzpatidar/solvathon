# ChitraKala Presenter & Math Guide

Event: IIST National Mathematics Day Celebration 2026 - Math Solvathon
Version: 1.0.0

Name meaning: *Chitra* (image) + *Kala* (art and component/fraction), matching rank-1 decomposition.

## Running Locally (Offline)

```powershell
# Interactive web app (127.0.0.1:8501)
uv run --no-sync streamlit run streamlit_app.py

# Standalone numerical proof (9 checks)
uv run --no-sync python verify_math.py

# Export 5 backup PNG charts to figures_out/
uv run --no-sync python verify_math.py --export-figures
```

## Five-Minute Demo Flow

1. **Tab 1: Live Compressor (~60s)**
   - Start on `Synthetic Landscape` (`RGB`, `320x320`). Point out both theoretical parameter ratio and real `CKZ1` bytes/BPP.
   - Click `k = 5`, then `95% Energy`, and switch to `Wipe Curtain` to drag across the split frame.
   - Compare `Typography & Grid` (sharp edges), `Checkerboard & Stripes` (exact rank 2), and `White Noise Control` (flat spectrum showing limits of compression).
   - Click `k_max` and slide above break-even to show the expanding-storage warning.
   - Open `CKZ1 Binary Container Inspector`, download `.ckz`, and upload it back to confirm CRC32-verified decoding.

2. **Tab 2: SVD Math Engine (~75s)**
   - Show the log singular-value spectrum and active `k` line.
   - Scrub the Rank-1 Layer Explorer and the first 5 cumulative thumbnails.
   - Walk through the Eckart-Young table: unclipped float64 error matches `sqrt(sum_{i>k} sigma_i^2)` and beats random orthonormal rank-`k` projections.
   - Click `Run 3-Way Benchmark` on the `2x2` matrix and then on a `16x16` crop to compare Golub-Reinsch, two-sided Power Iteration (CGS2), and Randomized SVD.

3. **Tab 3: RGB vs YCbCr (~45s)**
   - Keep total rank sum fixed (`K = 3k`) and drag luminance share from `33%` to `65%`.
   - Note the PSNR/SSIM change, real `CKZ1` byte parity, and faster chroma decay curves.

4. **Tab 4: SVD vs 2D-DCT (~60s)**
   - Compare `CKZ1 SVD`, `8x8 Block DCT` (band-grouped zigzag + zlib), and `Real JPEG` (libjpeg).
   - Switch between `Synthetic Landscape` and `Checkerboard & Stripes` to show where each method wins.
   - Use the 64 DCT basis tiles and 3-curve rate-distortion plot to explain why JPEG pairs a fixed DCT basis with RLE and Huffman coding.

5. **Tab 5: Derivations & Viva (~30s)**
   - Leave open for equations, complexity table, and judge Q&A.

## Formula Summary

- SVD: `A = U * Sigma * V^T = sum_{i=1..r} sigma_i * u_i * v_i^T`
- Eckart-Young-Mirsky: `||A - A_k||_F = sqrt(sum_{i=k+1..r} sigma_i^2)`, `||A - A_k||_2 = sigma_{k+1}`
- Exact integer break-even: `k * (m + n + 1) < m * n  <=>  k <= (m*n - 1) // (m + n + 1)` (`159` for `320x320`)
- MSE / PSNR: `MSE = ||A - A_k||_F^2 / (m*n)`, `PSNR = 10 * log10(255^2 / MSE)`
- 2D-DCT: `D[i, j] = alpha(i) * cos(((2j + 1) * i * pi) / (2N))`, `C = D B D^T`, `B = D^T C D`
- BT.601 full-range YCbCr:
  `Y = 0.299R + 0.587G + 0.114B`, `Cb = -0.168736R - 0.331264G + 0.5B + 128`, `Cr = 0.5R - 0.418688G - 0.081312B + 128`

## Hand-Worked 2x2 Example

For `A = [[3, 2], [2, 3]]`:
1. `A^T A = [[13, 12], [12, 13]]`, eigenvalues `lambda_1 = 25`, `lambda_2 = 1`.
2. Singular values: `sigma_1 = 5`, `sigma_2 = 1`.
3. Right singular vectors: `v_1 = [1, 1]/sqrt(2)`, `v_2 = [1, -1]/sqrt(2)`.
4. Left singular vectors: `u_i = (A v_i) / sigma_i`.
5. Rank-1 approximation: `A_1 = 5 u_1 v_1^T = [[2.5, 2.5], [2.5, 2.5]]`; `||A - A_1||_F = 1.0 = sigma_2`.

## References

- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika*, 1(3), 211-218.
- Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness. *SIAM Review*, 53(2), 217-288.
- Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press.
- ISO/IEC 10918-1 / ITU-T T.871 (JPEG quantization tables & full-range BT.601 transform).
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Trans. Image Processing*, 13(4), 600-612.
