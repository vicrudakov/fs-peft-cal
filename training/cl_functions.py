import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from adapters import AdapterTrainer
from utility_functions import trim_batch


class ReplayAdapterTrainer(AdapterTrainer):
    """A class to use AdapterTrainer for CAL with replay-based CL strategies CAL-DER and CAL-SD.

    Attributes
    ----------
    method : str
        The replay method to use. Must be one of 'der' or 'sd'.
    alpha : float
        The weight coefficient for the replay loss. Is used in CAL-DER and CAL-SD.
    beta : float
        The weight coefficient for the cross-entropy loss. Is used in CAL-DER.
    replay_size : int
        The replay size `r`: the number of buffer observations in the replay batch of every gradient step.
    buffer_inputs : dict[str, torch.Tensor] or None
        The stacked model inputs, including the true labels, of all observations from previous AL iterations
        (untrimmed, length 512).
    buffer_z : torch.Tensor or None
        The stacked z's of the buffer observations: logits (CAL-DER) or probability distributions (CAL-SD), computed
        with the model at the end of the AL iteration in which the observations were added.
    rng : numpy.random.Generator
        The random number generator for buffer sampling. Is set during the initialization with integer `seed`
        parameter.
    """

    def __init__(self, method, alpha, beta, replay_size, seed, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.method = method
        self.alpha = alpha
        self.beta = beta
        self.replay_size = replay_size

        self.buffer_inputs = None
        self.buffer_z = None

        self.rng = np.random.default_rng(seed)

    def update_buffer(self, model, dataset, device):
        """A function to append the current inputs, true labels, and predicted logits or probabilities to the replay
        buffer.

        Parameters
        ----------
        model : transformers.AutoAdapterModel
            The model being trained.
        dataset : torch.utils.data.Dataset
            The current dataset for training.
        device : torch.device
            The device on which to perform computation.

        Returns
        -------
        None.
        """
        model.eval()
        dataloader = DataLoader(
            dataset,
            batch_size=self.args.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=self.data_collator
        )

        # Compute the z's with the model trained in the current AL iteration
        z = []
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                logits = model(**batch)[1]

                # CAL-DER stores raw logits, CAL-SD stores probability distributions after softmax
                if self.method == 'der':
                    z.append(logits.detach().cpu())
                elif self.method == 'sd':
                    z.append(F.softmax(logits, dim=-1).detach().cpu())
        z = torch.cat(z)

        # Store the untrimmed inputs and labels in the same row order as the dataloader above
        inputs = {k: v.clone() for k, v in dataset[:].items()}

        # Append to the buffer
        if self.buffer_z is None:
            self.buffer_inputs, self.buffer_z = inputs, z
        else:
            self.buffer_inputs = {k: torch.cat([self.buffer_inputs[k], inputs[k]]) for k in self.buffer_inputs}
            self.buffer_z = torch.cat([self.buffer_z, z])

    def sample_replay_batch(self, device):
        """A function to sample a new replay batch from the whole replay buffer. Is called at every gradient step.

        Parameters
        ----------
        device : torch.device
            The device on which to perform computation.

        Returns
        -------
        tuple
            replay_inputs : dict[str, torch.Tensor]
                The model inputs and true labels of the replay batch, trimmed to its longest sequence.
            replay_z : torch.Tensor
                The stored z's (logits or probability distributions) of the replay batch.
        """
        # Uniform sampling without replacement from the whole buffer
        n_buffer = self.buffer_z.size(0)
        idx = torch.as_tensor(self.rng.choice(n_buffer, min(self.replay_size, n_buffer), replace=False))
        replay_inputs = trim_batch({k: v[idx] for k, v in self.buffer_inputs.items()})
        replay_inputs = {k: v.to(device) for k, v in replay_inputs.items()}
        replay_z = self.buffer_z[idx].to(device)
        return replay_inputs, replay_z

    def compute_loss(self, model, inputs, num_items_in_batch, return_outputs=False):
        """A function to compute the loss for the current training batch using CAL-DER or CAL-SD.

        Parameters
        ----------
        model : transformers.AutoAdapterModel
            The model being trained.
        inputs : dict
            The current training batch.
        num_items_in_batch : int
            Number of items in the current batch (for AdapterTrainer compatibility).
        return_outputs : bool, optional
            If True, returns a tuple of `(loss, outputs)`. Default is False.

        Returns
        -------
        torch.Tensor or tuple
            The computed total loss, optionally with model outputs.
        """
        # Loss on the training batch
        outputs = model(**inputs)
        train_loss = outputs[0]

        # If buffer is empty (AL iteration 0), standard loss is returned
        if self.buffer_z is None:
            return (train_loss, outputs) if return_outputs else train_loss

        # Sample a new replay batch for this gradient step
        replay_inputs, replay_z = self.sample_replay_batch(inputs["input_ids"].device)

        # Outputs and logits for the replay batch
        replay_outputs = model(**replay_inputs)
        replay_logits = replay_outputs[1]

        # Loss computation
        replay_ce_loss = replay_outputs[0]

        if self.method == 'der':
            raw_squared_errors = F.mse_loss(replay_logits, replay_z, reduction='none')
            mse_loss = raw_squared_errors.sum(dim=1).mean()

            total_loss = train_loss + self.alpha * mse_loss + self.beta * replay_ce_loss
        elif self.method == 'sd':
            current_al_size = len(self.train_dataset)
            previous_al_size = self.buffer_z.size(0)

            new_coef = current_al_size / (current_al_size + previous_al_size)
            old_coef = 1 - new_coef

            kl_loss = F.kl_div(F.log_softmax(replay_logits, dim=-1), replay_z, reduction='batchmean')
            replay_loss = self.alpha * kl_loss + (1 - self.alpha) * replay_ce_loss

            total_loss = new_coef * train_loss + old_coef * replay_loss

        return (total_loss, outputs) if return_outputs else total_loss