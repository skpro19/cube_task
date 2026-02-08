# Corrected ASCII Diagram with Both Normalizers

## 🎯 **Complete Forward Pass Flow (Corrected)**

```
INPUT OBSERVATIONS (32D)
         │
         ▼
┌─────────────────┐
│ running_mean_std│  ← Input normalization (normalize)
│   (32,)         │
└─────────────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│   actor_mlp     │     │   critic_mlp    │
│   Sequential    │     │   Sequential    │
│                 │     │   (empty)       │
│ (0) Linear 32→32│     │                 │
│ (1) ELU α=1.0   │     │   SHARED        │
│ (2) Linear 32→32│     │   WEIGHTS       │
│ (3) ELU α=1.0   │     │                 │
└─────────────────┘     └─────────────────┘
         │                       │
         └───────SHARED──────────┘
                       │
                       ▼
            ┌────────────────────┐
            │    FEATURES (32D)  │
            └────────────────────┘
                       │
            ┌──────────┴──────────┐
            │                     │
            ▼                     ▼
    ┌─────────────┐        ┌─────────────┐
    │   ACTOR     │        │   CRITIC    │
    │   HEAD      │        │   HEAD      │
    │             │        │             │
    │ mu: 32→7    │        │ value:32→1  │
    │ mu_act: Id  │        │ value_act:Id│
    │             │        │             │
    │ sigma_act:Id│        │             │
    └─────────────┘        └─────────────┘
            │                     │
            ▼                     ▼
    ┌─────────────┐        ┌─────────────┐
    │   OUTPUT    │        │   OUTPUT    │
    │             │        │             │
    │ mu[7]       │        │ value_raw[1]│
    │ sigma[7]    │        └─────────────┘
    └─────────────┘               │
                                  ▼
                       ┌─────────────────┐
                       │ value_mean_std │  ← Output denormalization (denorm)
                       │   (1,)         │
                       └─────────────────┘
                                  │
                                  ▼
                            value[1] ← Final normalized value
```

## ✅ **Both Normalizers Are Shown**

- **`running_mean_std`**: At the **top** - normalizes input observations
- **`value_mean_std`**: At the **bottom** - denormalizes output values

## 🔄 **Normalization Flow**

1. **Input**: Raw 32D observations → `running_mean_std` → Normalized features
2. **Processing**: MLP + Actor/Critic heads → Raw value output
3. **Output**: Raw value → `value_mean_std` → Final denormalized value

The diagram **does include both normalizers** - `running_mean_std` for inputs and `value_mean_std` for outputs!