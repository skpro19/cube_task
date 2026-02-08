# Network Architecture Diagram: Reach Task A2C Model

## 📊 **Layer-by-Layer Data Flow**

```
INPUT (32D observations)
         ↓
┌─────────────────────────────────────┐
│  running_mean_std: RunningMeanStd() │ ← Input normalization
└─────────────────────────────────────┘
         ↓
┌─────────────────────────────────────┐
│         a2c_network: Network         │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │     actor_cnn: Sequential()     │ │ ← Empty (no CNN layers)
│  │      (no layers)                 │ │
│  └─────────────────────────────────┘ │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │    critic_cnn: Sequential()     │ │ ← Empty (no CNN layers)
│  │     (no layers)                  │ │
│  └─────────────────────────────────┘ │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │         SHARED MLP PATH          │ │
│  │                                 │ │
│  │  actor_mlp: Sequential(         │ │
│  │    (0): Linear(32→32) ✓bias     │ │ ← Layer 1: 32→32
│  │    (1): ELU(alpha=1.0)          │ │ ← Activation 1
│  │    (2): Linear(32→32) ✓bias     │ │ ← Layer 2: 32→32
│  │    (3): ELU(alpha=1.0)          │ │ ← Activation 2
│  │  )                              │ │
│  │                                 │ │
│  │  critic_mlp: Sequential()       │ │ ← Empty (shared weights)
│  │                                 │ │
│  └─────────────────────────────────┘ │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │       ACTOR HEAD (Policy)       │ │
│  │                                 │ │
│  │  mu: Linear(32→7) ✓bias        │ │ ← Action means: 32→7
│  │  mu_act: Identity()             │ │ ← No activation
│  │                                 │ │
│  │  sigma_act: Identity()          │ │ ← No activation (fixed sigma)
│  └─────────────────────────────────┘ │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │      CRITIC HEAD (Value)        │ │
│  │                                 │ │
│  │  value: Linear(32→1) ✓bias     │ │ ← State value: 32→1
│  │  value_act: Identity()          │ │ ← No activation
│  └─────────────────────────────────┘ │
└─────────────────────────────────────┘
         ↓
OUTPUT: (mu[7], sigma[7], value[1])
         ↓
┌─────────────────────────────────────┐
│ value_mean_std: RunningMeanStd()    │ ← Value normalization
└─────────────────────────────────────┘
```

## 🔍 **Detailed Interpretation**

### **Entry Structure**
Each entry follows PyTorch's `nn.Module` naming convention:
```
(layer_name): LayerType(parameters...)
```

### **Layer Organization**

#### **1. Root Level Components**
```
Network(                                    # Root nn.Module container
  (value_mean_std): RunningMeanStd()     # Value output normalizer
  (running_mean_std): RunningMeanStd()   # Input normalizer
  (a2c_network): Network(...)            # Main A2C network
)
```

#### **2. Main Network Structure**
```
(a2c_network): Network(                   # Actor-Critic network
  (actor_cnn): Sequential()              # Actor CNN (empty)
  (critic_cnn): Sequential()             # Critic CNN (empty)
  (actor_mlp): Sequential(...)           # Actor MLP layers
  (critic_mlp): Sequential()             # Critic MLP (empty - shared)
  (value): Linear(...)                  # Value head
  (value_act): Identity()               # Value activation
  (mu): Linear(...)                     # Policy mean head
  (mu_act): Identity()                  # Policy activation
  (sigma_act): Identity()               # Policy std activation
)
```

#### **3. Sequential Container Breakdown**
```
(actor_mlp): Sequential(                 # Multi-layer perceptron
  (0): Linear(in_features=32,           # Layer index 0
       out_features=32, bias=True)
  (1): ELU(alpha=1.0)                   # Activation index 1
  (2): Linear(in_features=32,           # Layer index 2
       out_features=32, bias=True)
  (3): ELU(alpha=1.0)                   # Activation index 3
)
```

## 🚀 **Data Flow Path**

### **Forward Pass Sequence**
1. **Input**: `obs ∈ ℝ^(batch_size, 32)`
2. **Input Normalization**: `obs_norm = running_mean_std(obs)`
3. **Shared MLP**: `features = actor_mlp(obs_norm)`
4. **Parallel Heads**:
   - **Actor**: `mu = mu_act(mu_layer(features))`
   - **Critic**: `value_raw = value_act(value_layer(features))`
5. **Value Normalization**: `value = value_mean_std(value_raw)`

### **Final Outputs**
- **`mu`**: `ℝ^(batch_size, 7)` - Action distribution means
- **`sigma`**: `ℝ^(batch_size, 7)` - Action distribution stds (fixed)
- **`value`**: `ℝ^(batch_size, 1)` - State value estimates

## 📝 **Key Insights**

- **Shared Architecture**: Actor and critic share the MLP layers
- **Empty Sequential**: `Sequential()` means no layers (not `Sequential(empty)`)
- **Alternating Pattern**: Linear → Activation → Linear → Activation
- **Parallel Heads**: Actor and critic heads process the same features
- **Normalization**: Both input and value outputs are normalized
- **Fixed Sigma**: No learnable sigma layer (parameter-based)

This architecture implements the classic **Advantage Actor-Critic (A2C)** algorithm with shared feature extraction between policy and value networks.