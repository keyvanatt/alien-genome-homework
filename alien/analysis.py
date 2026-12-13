"""Parts 4 and 6: reading the trained models.

All functions take and return numpy arrays (use tensor.detach().cpu().numpy() to convert a tensor).
"""

import numpy as np


def find_synonyms(vectors: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of rows that are each other's most similar row, by cosine similarity after subtracting the mean row.

    vectors has shape (n, d), with one row per codon (for example rows of the embedding matrix). Returns the
    sorted list of pairs (i, j) with i < j such that j is the most similar row to i and i is the most similar row
    to j (a row is never compared with itself)."""
    n,d = vectors.shape
    centered_vectors = vectors - np.mean(vectors,axis=0)

    cosines_similarites = centered_vectors @ centered_vectors.T / (np.linalg.norm(centered_vectors,axis=1,keepdims=True)*np.linalg.norm(centered_vectors,axis=1,keepdims=True).T)
    np.fill_diagonal(cosines_similarites,-np.inf) 
    nn = np.argmax(cosines_similarites,axis=1)
    synonyms = []
    for i in range(n):
        j = nn[i].item()
        if i < j  and nn[j] == i:
            synonyms.append((i,j))
    return synonyms




def fourier_energy(rows: np.ndarray) -> np.ndarray:
    """Share of the energy of each frequency k = 1 .. (p-1)/2, for rows of shape (p, d) given in their order
    x = 0 .. p-1 (p odd).

    Subtract the mean row, then compute F[k] = sum_x rows[x] exp(-2 i pi k x / p), a vector of d complex numbers.
    The energy of frequency k is |F[k]|^2 + |F[p-k]|^2, summed over the d dimensions (k and p - k describe the
    same circle). Returns the (p-1)/2 energies divided by their sum."""

    p,d = rows.shape
    rows = rows - np.mean(rows,axis=0,keepdims=True)
    F = np.zeros((p+1,d),dtype=complex)

    for k in range(1,p):
        fourier_coeff = np.exp(-2j*np.pi*k*np.arange(p)/p)
        F[k] = np.sum(rows * fourier_coeff[:,None],axis=0)

    energies = np.linalg.norm(F,axis=1)**2 + np.linalg.norm(F[::-1],axis=1)**2
    energies = energies[1:(p-1)//2+1]
    energies /= np.sum(energies)

    return energies


def find_rule(sequences: np.ndarray, p: int) -> tuple[int, int, int]:
    """The coefficients (a, b, c), each in 0 .. p-1, of the rule x_t = (a x_{t-1} + b x_{t-2} + c) mod p that every
    sequence follows. sequences has shape (n, T) and holds integers mod p. You may assume that the rule exists and
    is unique."""

    sequences = sequences.astype(np.int64) 
    equations = np.stack([sequences[:,1:-1],sequences[:,:-2],sequences[:,2:]],axis=-1).reshape(-1,3)
    x1,x2,y = equations[0]

    a,b = np.divmod(np.arange(p*p),p)  # all the pairs (a,b)
    for d1,d2,dy in equations - equations[0]:
        keep = (a*d1 + b*d2 - dy) % p == 0
        a,b = a[keep],b[keep]
        if len(a) == 1:
            break

    a,b = int(a[0]),int(b[0])
    return a,b,int((y - a*x1 - b*x2) % p)
