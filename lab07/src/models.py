
import torch
import torch.nn as nn

torch.manual_seed(42)


class TeacherCNN(nn.Module):
    """
    Oversized CNN, approximately 1M parameters.
    Fashion-MNIST input: [B, 1, 28, 28]
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 160),
            nn.ReLU(),
            nn.Linear(160, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class StudentCNN(nn.Module):
    """
    Compact CNN, approximately 100K parameters.
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
    )


if __name__ == "__main__":

    torch.set_num_threads(2)

    teacher = TeacherCNN().eval()
    student = StudentCNN().eval()

    sample = torch.randn(2, 1, 28, 28)

    with torch.inference_mode():
        teacher_output = teacher(sample)
        student_output = student(sample)

    teacher_params = count_parameters(teacher)
    student_params = count_parameters(student)

    print("\n=== TEACHER CNN ===")
    print("Output:", teacher_output.shape)
    print("Parameters:", teacher_params)

    print("\n=== STUDENT CNN ===")
    print("Output:", student_output.shape)
    print("Parameters:", student_params)

    assert teacher_output.shape == (2, 10)
    assert student_output.shape == (2, 10)

    assert 900_000 <= teacher_params <= 1_200_000
    assert 90_000 <= student_params <= 120_000

    print("\nAll model checks passed!")
