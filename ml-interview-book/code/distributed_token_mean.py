"""Two real CPU ranks: collectives and unequal-token DDP vs a serial reference.
Run with an installed CPU-capable PyTorch: python distributed_token_mean.py.
No GPU or external service is used. Gloo needs local loopback sockets.
"""
from datetime import timedelta
from pathlib import Path
import os
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank,
                            world_size=world, timeout=timedelta(seconds=30))
    try:
        # These are real process-group operations, not list simulations.
        x = torch.tensor([float(rank + 1)], dtype=torch.float64)
        summed = x.clone()
        dist.all_reduce(summed)
        torch.testing.assert_close(summed, torch.tensor([3.], dtype=x.dtype))
        gathered = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(gathered, x)
        torch.testing.assert_close(torch.cat(gathered),
                                   torch.tensor([1., 2.], dtype=x.dtype))
        shared = torch.tensor([123. if rank == 0 else 0.])
        dist.broadcast(shared, src=0)
        assert shared.item() == 123.
        # A reduce-scatter followed by all-gather equals all-reduce here.
        whole = torch.arange(4, dtype=x.dtype) + rank
        expected = whole.clone()
        dist.all_reduce(expected)
        shard = torch.empty(2, dtype=x.dtype)
        dist.reduce_scatter_tensor(shard, whole, op=dist.ReduceOp.SUM)
        pieces = [torch.empty_like(shard) for _ in range(world)]
        dist.all_gather(pieces, shard)
        torch.testing.assert_close(torch.cat(pieces), expected)

        all_x = torch.tensor([[1.], [2.], [-1.], [3.]], dtype=torch.float64)
        all_y = torch.tensor([[2.], [0.], [1.], [4.]], dtype=torch.float64)
        for counts in ((3, 1), (0, 4), (0, 0)):
            model = torch.nn.Linear(1, 1, dtype=torch.float64)
            with torch.no_grad():
                model.weight.fill_(.25)
                model.bias.fill_(-.1)
            parallel = DDP(model)
            n = counts[rank]
            start = sum(counts[:rank])
            local_x, local_y = all_x[start:start+n], all_y[start:start+n]
            count = torch.tensor(float(n), dtype=torch.float64)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            total = int(count.item())
            if total == 0:
                # All ranks take the same branch before the DDP forward.
                # An optimizer step could still apply decay or momentum.
                continue
            prediction = parallel(local_x)
            loss_sum = .5 * (prediction - local_y).square().sum()
            (loss_sum * world / total).backward()
            # Independent serial objective over exactly the same tokens.
            residual = .25 * all_x[:total] - .1 - all_y[:total]
            want_w = (residual * all_x[:total]).mean().reshape(1, 1)
            want_b = residual.mean().reshape(1)
            torch.testing.assert_close(model.weight.grad, want_w)
            torch.testing.assert_close(model.bias.grad, want_b)
            metrics = torch.stack((loss_sum.detach(), loss_sum.new_tensor(n)))
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            torch.testing.assert_close(metrics[0] / metrics[1],
                                       .5 * residual.square().mean())
            optimizer = torch.optim.SGD(parallel.parameters(), lr=.2)
            optimizer.step()
            torch.testing.assert_close(model.weight, .25 - .2 * want_w)
            torch.testing.assert_close(model.bias, -.1 - .2 * want_b)
            state = torch.cat([p.detach().flatten() for p in model.parameters()])
            replicas = [torch.empty_like(state) for _ in range(world)]
            dist.all_gather(replicas, state)
            torch.testing.assert_close(replicas[0], replicas[1])
        if rank == 0:
            print('PASS: real collectives; unequal/empty-rank gradients, '
                  'detached metrics, identical updates, all-empty skip')
    finally:
        dist.destroy_process_group()


def main():
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    with tempfile.TemporaryDirectory(prefix='book-ddp-') as folder:
        uri = (Path(folder) / 'rendezvous').resolve().as_uri()
        mp.spawn(worker, args=(2, uri), nprocs=2, join=True)


if __name__ == '__main__':
    main()
