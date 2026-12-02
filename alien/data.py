"""Part 1: reading the genome.

The corpus is a list of lines of letters, one sequence per line. The functions below find the codons and turn the
lines into tensors of token ids. Token id i is the i-th codon of the vocabulary, sorted in alphabetical order.
"""

import torch
from huggingface_hub import hf_hub_download

REPO = "dlouapre/alien-genome"


def load_split(split: str) -> list[str]:
    """The lines of `train.txt` or `valid.txt` (split = "train" or "valid"), downloaded from the Hugging Face Hub.
    Provided."""
    path = hf_hub_download(REPO, f"{split}.txt", repo_type="dataset")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def find_codon_length(lines: list[str]) -> int:
    """The length of the codons (in letters) in which the lines are written.

    You may assume that every line is a whole number of codons and starts with a codon, that codons all have the
    same length (at most 10 letters), that the codons in use are at most a tenth of all the strings of that length
    that the alphabet allows, and that the corpus holds at least a few thousand codons."""

    possible_lenghts = list(range(2,11))
    alphabet =  set().union(*lines)
    for line in lines:
        i = 0
        while i < len(possible_lenghts):
            lenght = possible_lenghts[i]
            if len(line) % lenght != 0:
                possible_lenghts.remove(lenght)
            else:
                i+=1
    i = 0
    while i < len(possible_lenghts):
        lenght = possible_lenghts[i]
        condons_in_use = set()
        for line in lines:
            condons_in_use.update(split_into_codons(line,lenght))
        if len(condons_in_use) > len(alphabet)**lenght/10:
            possible_lenghts.remove(lenght)
        else:
            i+=1
#TODO : to improve
    return possible_lenghts[0]

def split_into_codons(line: str, codon_length: int) -> list[str]:
    """The codons of one line, in order."""
    condons = []
    for i in range(0,len(line),codon_length):
        condons.append(line[i:i+codon_length])
    return condons

def build_vocabulary(lines: list[str], codon_length: int) -> list[str]:
    """All the distinct codons that appear in the lines, sorted in alphabetical order."""
    vocab = set()
    for line in lines:
        vocab.update(split_into_codons(line,codon_length))

    return sorted(vocab)


def encode(lines: list[str], vocabulary: list[str], codon_length: int) -> torch.Tensor:
    """A tensor of token ids of shape (number of lines, codons per line), dtype torch.long. All lines have the
    same length. The token id of a codon is its index in `vocabulary`."""
    codons_ids = []
    vocab_index = {vocabulary[i] : i for i in range(len(vocabulary))}
    for i,line in enumerate(lines):
        codons_ids.append([])
        codons = split_into_codons(line,codon_length)
        for codon in codons:
            codons_ids[i].append(vocab_index[codon])

        codons_ids[i] = torch.tensor(codons_ids[i], dtype=torch.long)

    return torch.stack(codons_ids)


if __name__ == "__main__":

    lines = load_split("train")
    print(find_codon_length(lines))