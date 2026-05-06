import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

def get_model(num_classes=2, pretrained=True):
    """
    Returns a MobileNetV2 model adapted for our classification task.
    """
    if pretrained:
        weights = MobileNet_V2_Weights.DEFAULT
        model = mobilenet_v2(weights=weights)
    else:
        model = mobilenet_v2(weights=None)
        
    # Replace the classifier layer
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model

if __name__ == "__main__":
    # Test model instantiation
    model = get_model()
    print("Model created successfully.")
    print(model)
