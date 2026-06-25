from d2l import torch as d2l


def train_func(net, train_iter, test_iter, loss, trainer, num_epochs, device=d2l.try_all_gpus()):

    timer, num_batches = d2l.Timer(), len(train_iter)
    animator = d2l.Animator(
        xlabel="epoch",
        xlim=[1, num_epochs],
        ylim=[0, 1],
        legend=["train loss", "train acc", "test acc"],
    )
    net = net.to(device)
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(4)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            x, y = features.to(device), labels.to(device)
            net.train()
            trainer.zero_grad()
            pred = net(x)
            l = loss(pred, y)
            l.sum().backward()
            trainer.step()
            train_loss_sum = l.sum()
            train_acc_sum = d2l.accuracy(pred, y)
            metric.add(train_loss_sum, train_acc_sum, labels.shape[0], labels.numel())
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(
                    epoch + (i + 1) / num_batches,
                    (metric[0] / metric[2], metric[1] / metric[3], None),
                )
        test_acc = d2l.evaluate_accuracy_gpu(net, test_iter)
        animator.add(epoch + 1, (None, None, test_acc))
    print(
        f"loss {metric[0] / metric[2]:.3f}, train acc "
        f"{metric[1] / metric[3]:.3f}, test acc {test_acc:.3f}"
    )
    print(f"{metric[2] * num_epochs / timer.sum():.1f} examples/sec on {str(device)}")
