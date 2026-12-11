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

    N,T = sequences.shape

    triplet_n_t = [(0,2),(1,2),(2,2)]
    triplet_x = np.array([[sequences[n,t-1],sequences[n,t-2], 1] for (n,t) in triplet_n_t],dtype=int)


    #pow(np.linalg.det(X),-1,p)
    while int(round(np.linalg.det(triplet_x))) % p == 0: #on trouve un triplet inversible
        triplet_n_t = list(zip(np.random.choice(np.arange(N),3),np.random.choice(np.arange(2,T),3)))
        triplet_x = np.array([[sequences[n,t-1],sequences[n,t-2],1] for (n,t) in triplet_n_t],dtype=int)

    a_b_c = pow(int(round(np.linalg.det(triplet_x))),-1,p)*np.array([[(-1)**(i+j)*
                                                                     int(round(np.linalg.det(np.delete(np.delete(triplet_x,j,axis=1),i,axis=0)))) 
                                                                     for i in range(3)] for j in range(3)])@np.array([[sequences[n,t]] for (n,t) in triplet_n_t])
    a_b_c = a_b_c.squeeze()
    a,b,c = int(a_b_c[0]%p),int(a_b_c[1]%p),int(a_b_c[2]%p)

    assert np.all(sequences[:,2:] % p == (a*sequences[:,1:-1] + b*sequences[:,:-2] + c) % p)
    return a,b,c

