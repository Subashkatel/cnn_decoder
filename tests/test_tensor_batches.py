"""Training accepts arrays and tensors with identical optimizer behavior."""

import copy
from types import SimpleNamespace
import unittest

import torch

from training_data.planar_488.learning import train_one_step


class TensorBatchTests(unittest.TestCase):
    def test_tensor_and_numpy_batches_produce_identical_weight_updates(self):
        torch.manual_seed(27182818284621)
        tensor_model = torch.nn.Linear(2, 1)
        array_model = copy.deepcopy(tensor_model)
        inputs = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        labels = torch.tensor([[1.], [0.], [1.]])
        mask = torch.tensor([True])
        tensor_batch = SimpleNamespace(inputs=inputs, labels=labels, target_mask=mask)
        array_batch = SimpleNamespace(inputs=inputs.numpy(), labels=labels.numpy(),
                                      target_mask=mask.numpy())
        tensor_optimizer = torch.optim.SGD(tensor_model.parameters(), lr=.1)
        array_optimizer = torch.optim.SGD(array_model.parameters(), lr=.1)
        device = torch.device("cpu")
        tensor_loss = train_one_step(tensor_model, tensor_optimizer, tensor_batch, device)
        array_loss = train_one_step(array_model, array_optimizer, array_batch, device)
        self.assertEqual(tensor_loss, array_loss)
        for tensor_parameter, array_parameter in zip(tensor_model.parameters(), array_model.parameters()):
            torch.testing.assert_close(tensor_parameter, array_parameter, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
