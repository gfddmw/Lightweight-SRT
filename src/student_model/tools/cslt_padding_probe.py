"""Separate temporal zero-padding effects from batch-partner effects in eval mode."""
import torch


def probe_padding(model, inputs, partner):
    keys = ('joints', 'bones', 'motion')
    frames = inputs['joints'].shape[2]
    longer = partner['joints'].shape[2]
    if longer <= frames:
        raise ValueError('Partner must be longer than the probe')
    for group in (inputs, partner):
        shapes = [group[k].shape for k in keys]
        if len(set(shapes)) != 1 or shapes[0][0] != 1:
            raise ValueError('Each group needs matching single-sample streams')
    padded = {}
    for k in keys:
        shape = list(inputs[k].shape)
        shape[2] = longer
        padded[k] = inputs[k].new_zeros(shape)
        padded[k][:, :, :frames] = inputs[k]
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        device = inputs['joints'].device
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            outputs = [model(**inputs), model(**padded),
                       model(**{k: torch.cat([padded[k], partner[k]]) for k in keys})]
        valid = (frames + 3) // 4
        stages = {}
        for key in ('encoder_feat', 'ctc_logits'):
            stages[key] = [o[key][0, :valid].detach().float().cpu().clone() for o in outputs]
            if any(x.shape[0] != valid or not torch.isfinite(x).all() for x in stages[key]):
                raise ValueError('Nonfinite or truncated valid outputs')
        def drift(a, b):
            d = (a-b).abs()
            return dict(max_abs=float(d.max()), mean_abs=float(d.mean()))
        return dict(input_frames=frames, padded_frames=longer, valid_steps=valid,
                    padding={k: drift(v[0], v[1]) for k, v in stages.items()},
                    partner={k: drift(v[1], v[2]) for k, v in stages.items()},
                    logits=dict(zip(('single', 'padded', 'paired'), stages['ctc_logits'])))
    finally:
        for module, training in modes:
            module.training = training
