# Secure Flower runner

This package is a separate Flower 1.46 app. It reuses `core.config.IDSNet` and
the existing `data/client_<id>/X_train.npy` and `y_train.npy` shards.

Run from the repository root:

```powershell
python -m federated_secure.runner
```

The Flower 1.46 simulation runtime requires its optional Ray backend. Pass
`--help` for runner options. Configure distinct `partition-id` values (or
`client-id` values in a local deployment) from `0` to `num_clients - 1`.

The server uses Flower's `SecAggPlusWorkflow`; client middleware is ordered
`secaggplus_mod` outside `LocalDpMod`, so protocol-control messages are not
mistaken for training updates and only trained updates are noised before
masking. The published privacy report uses basic sequential composition:
`epsilon_per_round = total_epsilon / rounds` and
`delta_per_round = total_delta / rounds`. No sampling amplification is used.

The privacy unit is one logical client/organization's entire local shard
(replacement adjacency), not an individual record. This is client-level local
DP, not record-level DP. It assumes unique client identities, a clipped update
sensitivity of twice the configured L2 clipping norm, and one update per
client per round. SecAgg+ and DP are separate protections.

The launcher is a local simulation and does not expose a server listener.
`validate_transport_address` rejects non-loopback endpoints unless Flower
transport TLS certificates and SuperNode authentication are configured. For
remote deployments, configure those protections on SuperLink/SuperNode; this
package validates the settings but does not create or distribute TLS keys.
Never expose an unauthenticated Flower endpoint. The Python launcher uses
Flower's 1.46 simulation API, which is deprecated in favor of `flwr run` but
remains available in this version.
