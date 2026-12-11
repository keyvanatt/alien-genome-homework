"""Part 3: training.

The three functions at the top are unit-tested. The training script below them is yours to write and organize as
you like (here, in a notebook, or in other files); the grader only sees the checkpoints it produces, saved with
alien.checkpoint.save_checkpoint.
"""

import argparse
import json
import os
import time

import torch

from .checkpoint import save_checkpoint
from .data import build_vocabulary, encode, find_codon_length, load_split
from .model import ModelConfig, TransformerLM, count_parameters


def get_batch(data: torch.Tensor, batch_size: int, generator: torch.Generator | None = None):
    """A batch of batch_size sequences drawn at random (with replacement) from the rows of data, of shape (N, T).
    Returns (x, y), each of shape (batch_size, T - 1): x is the sequence without its last codon, y without its
    first codon, so that y[:, t] is the codon that follows x[:, t]. Use `generator` for the random draw."""
    N,T = data.shape
    batch_indices = torch.randint(0,N,(batch_size,),generator=generator)
    x = data[batch_indices,:-1]
    y = data[batch_indices,1:]
    return x,y


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss, for logits of shape (N, V) and targets of shape (N,) (token ids).
    Do not use F.cross_entropy or F.log_softmax. It must be stable for large logits."""
    N,V = logits.shape
    batch_lines = torch.arange(N,device=logits.device)
    correct_logit = logits[batch_lines,targets]
    max_logits = torch.amax(logits,dim=1,keepdim=True)
    ce_loss = torch.mean( -correct_logit + max_logits.squeeze() + torch.log(torch.sum(torch.exp(logits-max_logits),dim=1)))
    return ce_loss


def amino_acid_accuracy(logits: torch.Tensor, targets: torch.Tensor, amino_acid_of: torch.Tensor) -> float:
    """Accuracy at the level of amino acids, for logits of shape (N, V) and targets of shape (N,).

    amino_acid_of[i] is the amino acid (an integer from 0 to A - 1) of codon i. The probability of an amino acid is
    the sum of the probabilities (softmax of the logits) of its codons. A prediction is correct when the most
    probable amino acid is the amino acid of the target codon."""

    probas = torch.softmax(logits,dim=1) #(N,V)
    
    probas_acid = []
    for i in range(torch.max(amino_acid_of)+1):
        where = torch.nonzero(amino_acid_of==i).squeeze(dim=1)
        probas_acid.append(torch.sum(probas[:,where],dim=1))
    
    probas_acid = torch.stack(probas_acid).T

    selected_acid = torch.argmax(probas_acid,dim=1)
    
    return float(torch.mean((selected_acid == amino_acid_of[targets]).to(torch.float32)))


# Write your training script here (see Part 3 of the handout).
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--n_steps",type=int,default=1000)
    parser.add_argument("--batch_size",type=int,default=512)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=1)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_mlp", type=int, default=512)
    parser.add_argument("--attn_window", type=int, default=0,help="0: each codon attends to itself and all previous codons; w > 0: to itself and the w - 1 previous ones")
    parser.add_argument("--rope_base", type=float, default=10000.0)
    parser.add_argument("--run_name",default=str(int(time.time())))
    parser.add_argument("--lr",type=float, default=1e-5)
    parser.add_argument("--fixed_batch_size",type=int, default=2000)
    parser.add_argument("--K", type=int,default=100)
    parser.add_argument("--weight_decay",type=float, default=1e-2)
    parser.add_argument("--decay_norms",default=False, action="store_true")
    parser.add_argument("--scheduler",default=False, action="store_true")
    parser.add_argument("--scheduler_plateau",default=False, action="store_true")

    parser.add_argument("--amino_acid_accuracy",default=False, action="store_true")
    parser.add_argument("--beta1",default=0.9,type=float)
    parser.add_argument("--beta2",default=0.999,type=float)



    args = parser.parse_args()

    train_lines = load_split("train")
    valid_lines = load_split("valid")

    codon_length = find_codon_length(train_lines)
    vocabulary = build_vocabulary(train_lines,codon_length)

    train_data = encode(train_lines,vocabulary,codon_length)
    valid_data = encode(valid_lines,vocabulary,codon_length)

    device = args.device
    seed = args.seed 

    torch.manual_seed(seed)

    generator = torch.Generator("cpu")
    generator = generator.manual_seed(seed)

    config = ModelConfig(vocab_size=len(vocabulary),
                         d_model=args.d_model, 
                         n_layers=args.n_layers,
                         n_heads=args.n_heads,
                         d_mlp=args.d_mlp,
                         attn_window=args.attn_window,
                         rope_base=args.rope_base)

    folder = os.path.join("runs", args.run_name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    transformer = TransformerLM(config).to(device)


    if not args.decay_norms:
        no_decay = [p for name,p in transformer.named_parameters() if "norm" in name]
        decay = [p for name,p in transformer.named_parameters() if "norm" not in name]
        optimizer = torch.optim.AdamW(
            [
                {"params":decay, "weight_decay":args.weight_decay},
                {"params":no_decay,"weight_decay":0.0}
            ]
            ,lr=args.lr,betas=(args.beta1,args.beta2))
    else:
         optimizer=torch.optim.AdamW(transformer.parameters(),weight_decay=args.weight_decay,lr=args.lr,betas=(args.beta1,args.beta2))

    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/200, end_factor=1.0, total_iters=200)
    if args.scheduler_plateau:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/200, end_factor=1.0, total_iters=200)
        plateau = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)   # garde le lr tel quel
        decay = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=1/200, total_iters=3000)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, plateau, decay], milestones=[200, 5000])


    transformer.train()
    best_val_acc = 0

    train_losses = []
    val_losses = []
    val_accuracies = []
    val_aa_accuracies = []
    fixed_losses = []
    fixed_accuracies = []
    fixed_aa_accuracies = []
    
    
    x_fixed, y_fixed = get_batch(data=train_data,batch_size=args.fixed_batch_size,generator=generator)
    x_fixed = x_fixed.to(device)
    y_fixed = y_fixed.to(device)

    x_val = valid_data[:,:-1].to(device)
    y_val = valid_data[:,1:].to(device)

    print("Starting run", args.run_name ,"with", count_parameters(transformer),"parameters")
    print("Train shape:", tuple(train_data.shape) )
    print("Validation shape:",tuple(valid_data.shape))
    print("Number of epoch is approx : ", args.n_steps * args.batch_size / len(train_data))


    if args.amino_acid_accuracy:
        amino_acid_of = torch.tensor(json.load(open("amino_acid_of.json")),dtype=torch.int, device=device)
        assert len(amino_acid_of) == len(vocabulary)


    for step in range(args.n_steps):
        x,y = get_batch(data=train_data,batch_size=args.batch_size,generator=generator)
        x = x.to(device)
        y = y.to(device)

        logits = transformer(x)
        optimizer.zero_grad()
        loss = cross_entropy(logits[:,1:].reshape(-1, len(vocabulary)), y[:,1:].reshape(-1))
        loss.backward()
        optimizer.step()
        if args.scheduler or args.scheduler_plateau:
            scheduler.step()   # pyright: ignore[reportPossiblyUnboundVariable]
        train_losses.append(loss.detach().cpu().item())

        if step % args.K == 0 or step == args.n_steps-1:
            with torch.no_grad():

                logits_val = transformer(x_val)
                loss_val = cross_entropy(logits_val[:,1:].reshape(-1, len(vocabulary)), y_val[:,1:].reshape(-1)).cpu().item()
                acc_val = torch.mean((torch.argmax(logits_val[:,1:],dim=2) == y_val[:,1:]).float()).cpu().item()

                val_losses.append(loss_val)
                val_accuracies.append(acc_val)
                print("Validation at step",step)
                print("CE:",loss_val)
                print("Accuracy:",acc_val) 
                if args.amino_acid_accuracy:
                    acc_AA_val = amino_acid_accuracy(logits_val[:,1:].reshape(-1, len(vocabulary)), y_val[:,1:].reshape(-1),amino_acid_of)
                    val_aa_accuracies.append(acc_AA_val)
                    print("Amino Acid Accuracy:",acc_AA_val)

                logits_fixed = transformer(x_fixed)
                loss_fixed = cross_entropy(logits_fixed[:,1:].reshape(-1, len(vocabulary)), y_fixed[:,1:].reshape(-1)).cpu().item()
                acc_fixed = torch.mean((torch.argmax(logits_fixed[:,1:],dim=2) == y_fixed[:,1:]).float()).cpu().item()
                fixed_losses.append(loss_fixed)
                fixed_accuracies.append(acc_fixed)
                print("On fixed batch at step",step)
                print("CE:",loss_fixed)
                print("Accuracy:",acc_fixed) 
                if args.amino_acid_accuracy:
                    acc_AA_fixed = amino_acid_accuracy(logits_fixed[:,1:].reshape(-1, len(vocabulary)), y_fixed[:,1:].reshape(-1),amino_acid_of)
                    fixed_aa_accuracies.append(acc_AA_fixed)
                    print("Amino Acid Accuracy:",acc_AA_fixed)


                subfolder = os.path.join(folder, str(step))
                save_checkpoint(transformer,subfolder,step,vocabulary)

                losses = {"train":train_losses,"validation":val_losses,"fixed_batch":fixed_losses}

                if args.amino_acid_accuracy:
                    accuracies = {"validation":val_accuracies,"fixed_batch":fixed_accuracies,
                                  "aa_validation":val_aa_accuracies, "aa_fixed_batch":fixed_aa_accuracies}
                else:
                    accuracies = {"validation":val_accuracies,"fixed_batch":fixed_accuracies}

                with open(os.path.join(subfolder, "losses.json"), "w") as f:
                    json.dump(losses, f, indent=2)
                with open(os.path.join(subfolder, "accuracies.json"), "w") as f:
                            json.dump(accuracies, f, indent=2)
