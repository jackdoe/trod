import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import requests
import math

# ========== MODEL DEFINITION ==========

class TokenMixer(nn.Module):
    """Cross-token communication via CAUSAL self-attention"""
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # CRITICAL: Create causal mask so tokens can't see the future
        seq_len = x.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask, need_weights=False)
        return self.norm(x + self.dropout(attn_out))

class Router(nn.Module):
    """Decides which tokens should be processed vs skipped"""
    def __init__(self, d_model):
        super().__init__()
        self.weight_proj = nn.Linear(d_model, 1)
        
    def forward(self, x, capacity_ratio=0.5):
        weights = self.weight_proj(x).squeeze(-1)
        batch_size, seq_len = weights.shape
        k = max(1, int(seq_len * capacity_ratio))
        
        _, top_k_indices = torch.topk(weights, k, dim=1)
        mask = torch.zeros_like(weights)
        mask.scatter_(1, top_k_indices, 1.0)
        
        return mask, weights

class ReasoningBlock(nn.Module):
    """Single reasoning block with token mixing"""
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        self.mixer = TokenMixer(d_model, dropout=dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, y, z):
        combined = x + y + z
        mixed = self.mixer(combined)
        z_new = z + self.mlp(self.norm(mixed))
        return z_new

class RecursiveMixtureOfDepths(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layers=2, 
                 n_recursions=4, n_improvements=3, capacity_ratio=0.5, dropout=0.1):
        super().__init__()
        
        self.d_model = d_model
        self.n_recursions = n_recursions
        self.n_improvements = n_improvements
        self.capacity_ratio = capacity_ratio
        
        self.input_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 512, d_model) * 0.02)
        
        self.routers = nn.ModuleList([
            Router(d_model) for _ in range(n_recursions)
        ])
        
        self.reasoning_blocks = nn.ModuleList([
            ReasoningBlock(d_model, dropout=dropout) for _ in range(n_layers)
        ])
        
        self.answer_update = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        
        self.output_head = nn.Linear(d_model, vocab_size)
        self.halt_predictor = nn.Linear(d_model, 1)
        
    def latent_recursion(self, x, y, z, use_routing=True):
        for i, block in enumerate(self.reasoning_blocks):
            if use_routing and i < len(self.routers):
                mask, _ = self.routers[i](z, self.capacity_ratio)
                mask = mask.unsqueeze(-1)
                z_update = block(x, y, z)
                z = z * (1 - mask) + z_update * mask
            else:
                z = block(x, y, z)
        return z
    
    def update_answer(self, y, z):
        combined = torch.cat([y, z], dim=-1)
        y_update = self.answer_update(combined)
        return y + y_update
    
    def forward(self, x_tokens, y_init=None, n_sup_steps=None):
        batch_size, seq_len = x_tokens.shape
        n_sup_steps = n_sup_steps or self.n_improvements
        
        x = self.input_embed(x_tokens)
        x = x + self.pos_embed[:, :seq_len, :]
        
        y = torch.zeros_like(x) if y_init is None else y_init
        z = torch.zeros_like(x)
        
        improvements = []
        halt_probs = []
        
        for step in range(n_sup_steps):
            # Blind recursions (self-observation)
            with torch.no_grad():
                for _ in range(self.n_recursions - 1):
                    z = self.latent_recursion(x, y, z, use_routing=True)
            
            # Supervised recursion
            z = self.latent_recursion(x, y, z, use_routing=True)
            y = self.update_answer(y, z)
            
            logits = self.output_head(y)
            improvements.append(logits)
            
            halt_logits = self.halt_predictor(y.mean(dim=1))
            halt_probs.append(torch.sigmoid(halt_logits))
            
            y = y.detach()
            z = z.detach()
        
        return {
            'logits': logits,
            'all_logits': improvements,
            'halt_probs': halt_probs
        }
    
    def compute_loss(self, outputs, targets):
        loss = F.cross_entropy(
            outputs['logits'].reshape(-1, outputs['logits'].size(-1)),
            targets.reshape(-1)
        )
        
        aux_loss = 0
        for logits in outputs['all_logits'][:-1]:
            aux_loss += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
        aux_loss /= max(1, len(outputs['all_logits']) - 1)
        
        halt_loss = 0
        for i, halt_prob in enumerate(outputs['halt_probs']):
            with torch.no_grad():
                pred_tokens = outputs['all_logits'][i].argmax(dim=-1)
                should_halt = (pred_tokens == targets).float().mean()
            halt_loss += F.binary_cross_entropy(
                halt_prob.squeeze(), 
                should_halt.expand_as(halt_prob.squeeze())
            )
        halt_loss /= len(outputs['halt_probs'])
        
        total_loss = loss + 0.3 * aux_loss + 0.1 * halt_loss
        
        return total_loss, loss, aux_loss, halt_loss


# ========== DATA LOADING ==========

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        
    def encode(self, text):
        return [self.char_to_idx[ch] for ch in text]
    
    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])

class ShakespeareDataset(Dataset):
    def __init__(self, text, tokenizer, seq_len=128):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.data = tokenizer.encode(text)
        
    def __len__(self):
        return len(self.data) - self.seq_len - 1
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx + self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[idx + 1:idx + self.seq_len + 1], dtype=torch.long)
        return x, y

def download_shakespeare():
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    response = requests.get(url)
    return response.text


# ========== TRAINING ==========

def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    total_main = 0
    total_aux = 0
    total_halt = 0
    correct = 0
    total = 0
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        outputs = model(x)
        loss, main_loss, aux_loss, halt_loss = model.compute_loss(outputs, y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_main += main_loss.item()
        total_aux += aux_loss.item()
        total_halt += halt_loss.item()
        
        # Track accuracy
        with torch.no_grad():
            pred = outputs['logits'].argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += y.numel()
        
        if batch_idx % 100 == 0:
            acc = 100.0 * correct / total
            perplexity = math.exp(total_main / (batch_idx + 1))
            print(f"Epoch {epoch} [{batch_idx}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f} (main: {main_loss.item():.4f}, "
                  f"aux: {aux_loss.item():.4f}, halt: {halt_loss.item():.4f}) "
                  f"Acc: {acc:.2f}% PPL: {perplexity:.2f}")
    
    n = len(dataloader)
    acc = 100.0 * correct / total
    perplexity = math.exp(total_main / n)
    return total_loss/n, total_main/n, total_aux/n, total_halt/n, acc, perplexity

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200, temperature=0.8, top_p=0.95, device='cuda'):
    model.eval()
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)
    
    for _ in range(max_new_tokens):
        if tokens.size(1) > 512:
            tokens = tokens[:, -512:]
        
        outputs = model(tokens)
        logits = outputs['logits'][:, -1, :] / temperature
        
        # Top-p (nucleus) sampling
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumsum_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        # Scatter back to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')
        
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, next_token], dim=1)
    
    return tokenizer.decode(tokens[0].tolist())


# ========== MAIN ==========

def main():
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Download data
    print("Downloading Tiny Shakespeare...")
    text = download_shakespeare()
    print(f"Dataset size: {len(text)} characters")
    
    # Create tokenizer
    tokenizer = CharTokenizer(text)
    print(f"Vocabulary size: {tokenizer.vocab_size} characters")
    print(f"Vocab: {''.join(tokenizer.idx_to_char.values())[:50]}...")
    
    # Split data
    split_idx = int(0.9 * len(text))
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    
    # Create datasets with smaller batch size
    seq_len = 128
    train_dataset = ShakespeareDataset(train_text, tokenizer, seq_len)
    val_dataset = ShakespeareDataset(val_text, tokenizer, seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    print(f"Training batches: {len(train_loader)}, Validation batches: {len(val_loader)}")
    
    # Create model with LESS aggressive settings
    model = RecursiveMixtureOfDepths(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        n_layers=2,  # Fewer layers
        n_recursions=3,  # Fewer recursions
        n_improvements=2,  # Fewer improvement steps
        capacity_ratio=0.7,  # Process MORE tokens (70% instead of 40%)
        dropout=0.2  # More dropout to prevent overfitting
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Optimizer with LOWER learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    
    # Training loop
    n_epochs = 10
    for epoch in range(n_epochs):
        print(f"\n{'='*60}\nEpoch {epoch+1}/{n_epochs}\n{'='*60}")
        
        train_loss, train_main, train_aux, train_halt, train_acc, train_ppl = train_epoch(
            model, train_loader, optimizer, device, epoch+1
        )
        
        print(f"\nTrain Loss: {train_loss:.4f} "
              f"(main: {train_main:.4f}, aux: {train_aux:.4f}, halt: {train_halt:.4f})")
        print(f"Train Accuracy: {train_acc:.2f}% | Perplexity: {train_ppl:.2f}")
        
        scheduler.step()
        
        # Generate sample every epoch
        #if (epoch + 1) % 1 == 0:
        if True:
            print("\n" + "="*60)
            print("Generated sample:")
            print("="*60)
            sample = generate(model, tokenizer, "ROMEO:\n", max_new_tokens=200, 
                            temperature=1.0, device=device)  # Higher temperature
            print(sample)
            print("="*60)
    
    # Final generation
    print("\n" + "="*60)
    print("FINAL GENERATIONS")
    print("="*60)
    
    prompts = [
        "JULIET:\n",
        "First Citizen:\n",
        "KING HENRY:\n"
    ]
    
    for prompt in prompts:
        print(f"\nPrompt: {prompt}")
        print("-" * 60)
        sample = generate(model, tokenizer, prompt, max_new_tokens=200, 
                         temperature=0.9, top_p=0.95, device=device)
        print(sample)
        print()

if __name__ == "__main__":
    main()
