"""Shared training and callback primitives."""
import torch
from peft import LoraConfig, inject_adapter_in_model

class Callback:
    """Callback的抽象基类"""
    def on_train_begin(self, trainer): pass
    def on_train_end(self, trainer): pass
    def on_epoch_begin(self, trainer): pass
    def on_epoch_end(self, trainer): pass
    def on_validation_end(self, trainer): pass
    def on_step_begin(self, trainer): pass
    def on_step_end(self, trainer): pass


class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        
    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self
        
        
    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules
    
    
    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        return trainable_param_names
    
    
    def add_lora_to_model(self, model, target_modules, lora_rank, lora_alpha=None):
        """
        为模型添加单个LoRA适配器

        Args:
            model: 要添加LoRA的模型
            target_modules: 目标模块列表
            lora_rank: LoRA的秩
            lora_alpha: LoRA的alpha参数，如果为None则等于lora_rank

        Returns:
            添加了LoRA的模型
        """
        if lora_alpha is None:
            lora_alpha = lora_rank # lora_alpha是用于调整lora的效果的参数，这里默认lora_alpha=lora_rank，则训练的时候的归一化系数是1
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules
        )
        model = inject_adapter_in_model(lora_config, model)
        return model

    def add_multiple_loras_to_model(self, model, lora_configs):
        for config in lora_configs:
            lora_config = LoraConfig(
                r=config["lora_rank"],
                lora_alpha=config.get("lora_alpha", config["lora_rank"]),
                target_modules=config["target_modules"].split(",")
            )
            model = inject_adapter_in_model(
                lora_config, 
                model, 
                adapter_name=config["adapter_name"]
                )
        return model
    
    
    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}
        if remove_prefix is not None:
            state_dict_ = {}
            for name, param in state_dict.items():
                if name.startswith(remove_prefix):
                    name = name[len(remove_prefix):]
                state_dict_[name] = param
            state_dict = state_dict_
        return state_dict
