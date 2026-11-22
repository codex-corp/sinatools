import os
import torch
import logging
import natsort
import glob

logger = logging.getLogger(__name__)

# Checkpoints trained under torch.nn.DataParallel store every parameter with a
# "module." prefix. Only that wrapper prefix is normalized.
_WRAPPER_PREFIX = "module."
# Non-persistent buffer saved by older transformers versions; it is not a
# trained parameter and is absent from current model state dicts.
_COMPATIBILITY_BUFFERS = ("bert.embeddings.position_ids",)


def _normalise_checkpoint_state(state):
    """Drop the known DataParallel wrapper prefix and reject collisions."""
    normalised = {}
    collisions = []
    for key, value in state.items():
        if not isinstance(key, str):
            raise RuntimeError(f"Checkpoint state key is not a string: {key!r}")
        normalised_key = (
            key[len(_WRAPPER_PREFIX):] if key.startswith(_WRAPPER_PREFIX) else key
        )
        if normalised_key in normalised:
            collisions.append(normalised_key)
        normalised[normalised_key] = value
    if collisions:
        raise RuntimeError(
            "Checkpoint parameter names collide after removing the DataParallel "
            f"'module.' wrapper: {sorted(collisions)[:5]}"
        )
    return normalised


class BaseTrainer:
    def __init__(
        self,
        model=None,
        max_epochs=50,
        optimizer=None,
        scheduler=None,
        loss=None,
        train_dataloader=None,
        val_dataloader=None,
        test_dataloader=None,
        log_interval=10,
        summary_writer=None,
        output_path=None,
        clip=5,
        patience=5
    ):
        self.model = model
        self.max_epochs = max_epochs
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss = loss
        self.log_interval = log_interval
        self.summary_writer = summary_writer
        self.output_path = output_path
        self.current_timestep = 0
        self.current_epoch = 0
        self.clip = clip
        self.patience = patience

    def tag(self, dataloader, is_train=True):
        """
        Given a dataloader containing segments, predict the tags
        :param dataloader: torch.utils.data.DataLoader
        :param is_train: boolean - True for training model, False for evaluation
        :return: Iterator
                    subwords (B x T x NUM_LABELS)- torch.Tensor - BERT subword ID
                    gold_tags (B x T x NUM_LABELS) - torch.Tensor - ground truth tags IDs
                    tokens - List[arabiner.data.dataset.Token] - list of tokens
                    valid_len (B x 1) - int - valiud length of each sequence
                    logits (B x T x NUM_LABELS) - logits for each token and each tag
        """
        for subwords, gold_tags, tokens, masks, valid_len in dataloader:
            self.model.train(is_train)

            if torch.cuda.is_available():
                subwords = subwords.cuda()
                gold_tags = gold_tags.cuda()

            if is_train:
                self.optimizer.zero_grad()
                logits = self.model(subwords)
            else:
                with torch.no_grad():
                    logits = self.model(subwords)

            yield subwords, gold_tags, tokens, valid_len, logits

    def segments_to_file(self, segments, filename):
        """
        Write segments to file
        :param segments: [List[arabiner.data.dataset.Token]] - list of list of tokens
        :param filename: str - output filename
        :return: None
        """
        with open(filename, "w") as fh:
            results = "\n\n".join(["\n".join([t.__str__() for t in segment]) for segment in segments])
            fh.write("Token\tGold Tag\tPredicted Tag\n")
            fh.write(results)
            logging.info("Predictions written to %s", filename)

    def save(self):
        """
        Save model checkpoint
        :return:
        """
        filename = os.path.join(
            self.output_path,
            "checkpoints",
            "checkpoint_{}.pt".format(self.current_epoch),
        )

        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": self.current_epoch
        }

        logger.info("Saving checkpoint to %s", filename)
        torch.save(checkpoint, filename)

    def load(self, checkpoint_path):
        """
        Load model checkpoint
        :param checkpoint_path: str - path/to/checkpoints
        :return: None
        """
        checkpoint_files = natsort.natsorted(
            glob.glob(f"{checkpoint_path}/checkpoint_*.pt")
        )
        if not checkpoint_files:
            raise FileNotFoundError(
                f"No checkpoint_*.pt files found under {checkpoint_path}"
            )
        checkpoint_path = checkpoint_files[-1]

        logger.info("Loading checkpoint %s", checkpoint_path)

        device = None if torch.cuda.is_available() else torch.device('cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} does not contain a 'model' state"
            )
        state = checkpoint["model"]
        if not isinstance(state, dict) or not state:
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} contains an empty model state"
            )
        state = _normalise_checkpoint_state(state)

        if self.model is None:
            raise RuntimeError("Cannot load a checkpoint without a target model")
        wrapped = isinstance(self.model, torch.nn.DataParallel)
        target = self.model.module if wrapped else self.model
        expected = target.state_dict()

        missing = sorted(set(expected) - set(state))
        extras = sorted(set(state) - set(expected))
        unexpected = [key for key in extras if key not in _COMPATIBILITY_BUFFERS]
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint does not match the model: "
                f"missing={missing[:5]} (count={len(missing)}), "
                f"unexpected={unexpected[:5]} (count={len(unexpected)})"
            )
        for key, target_tensor in expected.items():
            source_tensor = state[key]
            source_shape = tuple(getattr(source_tensor, "shape", ()))
            if source_shape != tuple(target_tensor.shape):
                raise RuntimeError(
                    f"Checkpoint tensor shape mismatch for {key}: "
                    f"checkpoint={source_shape}, model={tuple(target_tensor.shape)}"
                )

        load_state = {
            (f"{_WRAPPER_PREFIX}{key}" if wrapped else key): state[key]
            for key in expected
        }
        self.model.load_state_dict(load_state, strict=True)
        logger.info(
            "Loaded checkpoint %s (size=%d bytes, epoch=%s, parameters=%d, "
            "compatibility_buffers=%s)",
            checkpoint_path,
            os.path.getsize(checkpoint_path),
            checkpoint.get("epoch"),
            len(expected),
            sorted(set(extras) & set(_COMPATIBILITY_BUFFERS)),
        )