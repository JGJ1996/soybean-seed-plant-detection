# models/matcher.py
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


class HungarianMatcher_Crowd(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_point: float = 0.05):
        super().__init__()
        self.cost_class = cost_class
        self.cost_point = cost_point

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        outputs:
          - pred_logits: [B, Q, 2]  (2 classes: object=0, no-object=1)
          - pred_points: [B, Q, 2]  (x,y in pixels)
        targets: list[dict], each dict has:
          - point: [N,2]  (x,y)
          - labels(optional): [N]   (if missing, we create labels=0 (object))
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # flatten targets if someone returns [dict] instead of dict
        fixed_targets = []
        for t in targets:
            if isinstance(t, (list, tuple)):
                if len(t) == 0:
                    fixed_targets.append({"point": torch.zeros((0, 2), device=outputs["pred_logits"].device)})
                else:
                    fixed_targets.append(t[0])
            else:
                fixed_targets.append(t)
        targets = fixed_targets

        out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [B*Q,2]
        out_pts = outputs["pred_points"].flatten(0, 1)              # [B*Q,2]

        # concat target points
        tgt_pts = torch.cat([v["point"] for v in targets], dim=0) if len(targets) else torch.zeros((0, 2), device=out_pts.device)

        # labels 없으면 object class=0으로 생성
        tgt_ids_list = []
        for v in targets:
            if "labels" in v and v["labels"] is not None:
                tgt_ids_list.append(v["labels"].to(torch.int64))
            else:
                n = v["point"].shape[0]
                tgt_ids_list.append(torch.zeros((n,), dtype=torch.int64, device=out_prob.device))
        tgt_ids = torch.cat(tgt_ids_list, dim=0) if len(tgt_ids_list) else torch.zeros((0,), dtype=torch.int64, device=out_prob.device)

        # costs
        # class cost: -P(class=tgt)
        if tgt_ids.numel() > 0:
            cost_class = -out_prob[:, tgt_ids]  # [B*Q, sumN]
        else:
            cost_class = out_prob.new_zeros((out_prob.shape[0], 0))

        # point cost
        if tgt_pts.numel() > 0:
            cost_point = torch.cdist(out_pts, tgt_pts, p=2)  # [B*Q,sumN]
        else:
            cost_point = out_pts.new_zeros((out_pts.shape[0], 0))

        C = self.cost_class * cost_class + self.cost_point * cost_point
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [v["point"].shape[0] for v in targets]
        indices = []
        start = 0
        for b, size in enumerate(sizes):
            if size == 0:
                indices.append((torch.empty((0,), dtype=torch.int64), torch.empty((0,), dtype=torch.int64)))
                continue
            c = C[b, :, start : start + size]
            row_ind, col_ind = linear_sum_assignment(c)
            indices.append((torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)))
            start += size

        return indices


def build_matcher_crowd(args):
    cost_class = getattr(args, "set_cost_class", 1.0)
    cost_point = getattr(args, "set_cost_point", 0.05)
    return HungarianMatcher_Crowd(cost_class=cost_class, cost_point=cost_point)
