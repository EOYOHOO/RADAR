import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, HeteroConv
from torch_geometric.data import HeteroData, Batch

class GatingFusion(nn.Module):
    def __init__(self, hidden_size):
        super(GatingFusion, self).__init__()
        self.hidden_size = hidden_size

        # 定义用于计算门控信号的 MLP
        # 输入是两个向量的拼接 (2 * hidden_size)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),  # 使用平滑的激活函数增加非线性
            nn.Sigmoid()  # Sigmoid 函数确保输出值在 (0, 1) 区间，作为门控信号
        )

        # 添加一个输出MLP，对融合后的向量做进一步的非线性变换
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU()
        )

        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, nl_vec, context_embs):
        # 1. 将两个向量拼接，作为计算门控信号的输入
        combined_vec = torch.cat([nl_vec, context_embs], dim=1)

        # 2. 通过 MLP 计算门控信号 gate
        gate = self.gate_mlp(combined_vec)

        # 3. 应用门控机制进行加权融合
        #    gate 越接近 1，nl_vec 的权重越大
        #    gate 越接近 0，context_embs 的权重越大
        gated_fused_vec = gate * nl_vec + (1 - gate) * context_embs

        #    将融合后的信息作为对原始 nl_vec 的一个增量更新
        output_vec = self.output_mlp(gated_fused_vec)
        final_vec = self.layer_norm(gated_fused_vec + output_vec)

        return final_vec

class ContextGNNEncoderHetero(nn.Module):
    def __init__(self, hidden_size=768, gat_heads=4, gat_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.gat_layers = gat_layers
        self.gat_heads = gat_heads

        # Keep semantic node types independent, as requested.
        self.in_linear_dict = nn.ModuleDict({
            'query': nn.Linear(hidden_size, hidden_size),
            'package': nn.Linear(hidden_size, hidden_size),
            'function': nn.Linear(hidden_size, hidden_size),
            'hub': nn.Linear(hidden_size, hidden_size),
        })

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # IMPORTANT: every GNN layer uses the same relation set, matching the
        # original implementation style. No staged routing and no extra gate.
        for _ in range(gat_layers):
            relations = {
                # Local structural relations among real functions.
                ('function', 'calls', 'function'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('function', 'is_called_by', 'function'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Explicit Function <-> Hub routing.
                ('function', 'gathers_to', 'hub'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('hub', 'broadcasts_to', 'function'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Package <-> Function context.
                ('package', 'in_context_of', 'function'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('function', 'context_for', 'package'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Explicit Package <-> Hub context, reproducing the old behavior
                # where pseudo-hubs were function slots connected to packages.
                ('package', 'in_context_of_hub', 'hub'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('hub', 'context_for_package', 'package'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Query <-> Package.
                ('query', 'attends_to', 'package'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('package', 'attended_by', 'query'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Query <-> real Function.
                ('query', 'attends_to', 'function'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('function', 'attended_by', 'query'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),

                # Query <-> explicit Hub. This restores the old implicit path in
                # which query connected to every function slot, including pseudo-hubs.
                ('query', 'attends_to', 'hub'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
                ('hub', 'attended_by', 'query'): GATv2Conv(
                    -1, hidden_size // gat_heads, heads=gat_heads, add_self_loops=False
                ),
            }

            self.convs.append(HeteroConv(relations, aggr='sum'))
            self.norms.append(nn.ModuleDict({
                'query': nn.LayerNorm(hidden_size),
                'package': nn.LayerNorm(hidden_size),
                'function': nn.LayerNorm(hidden_size),
                'hub': nn.LayerNorm(hidden_size),
            }))

        self.output_mlp = nn.Linear(hidden_size, hidden_size)

    def forward(self, batched_data: Batch):
        x_dict = batched_data.x_dict
        edge_index_dict = batched_data.edge_index_dict

        # Type-specific projection; Hub remains independent from Function.
        for node_type, x in x_dict.items():
            x_dict[node_type] = F.gelu(self.in_linear_dict[node_type](x))

        # Same residual/LN/GELU update pattern as the original implementation.
        for i, conv in enumerate(self.convs):
            x_dict_input = x_dict
            x_dict_updates = conv(x_dict_input, edge_index_dict)
            x_dict_next = {}

            for node_type in x_dict_input.keys():
                x_original = x_dict_input[node_type]
                x_update = x_dict_updates.get(node_type, torch.zeros_like(x_original))
                x_res = x_original + x_update
                x_norm = self.norms[i][node_type](x_res)
                x_dict_next[node_type] = F.gelu(x_norm)

            x_dict = x_dict_next

        query_final_emb = x_dict['query']
        return self.output_mlp(query_final_emb)


class Model(nn.Module):
    def __init__(self, encoder, num_hubs=5):
        super(Model, self).__init__()
        self.encoder = encoder
        self.embeddings = encoder.embeddings

        # 获取隐藏层大小
        hidden_size = 768

        # Explicit learnable virtual hubs. These are graph nodes, not padded
        # token sequences, so their number is fixed and independent of context size.
        self.num_hubs = int(num_hubs)
        if self.num_hubs < 1:
            raise ValueError("num_hubs must be >= 1")
        self.hub_embeddings = nn.Parameter(torch.empty(self.num_hubs, hidden_size))
        nn.init.normal_(self.hub_embeddings, mean=0.0, std=0.001)

        self.context_gnn_encoder = ContextGNNEncoderHetero(hidden_size=768, gat_heads=4, gat_layers=2)

        self.FusionModule = GatingFusion(hidden_size=hidden_size)

        self.code_residual_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, 1),
            nn.Sigmoid()
        )

        self.nl_residual_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, 1),
            nn.Sigmoid()
        )

    def forward(self, code_inputs=None, nl_inputs=None, context_inputs=None, levels=None):
        if code_inputs is not None:
            # 1. 开启 output_hidden_states=True 获取所有层信息
            output = self.encoder(code_inputs,
                                  attention_mask=code_inputs.ne(1),
                                  output_hidden_states=True)

            # 2. 计算基线输出 (output_org): 对最后一层做 Masked Mean Pooling
            output_org = output[0]  # 形状: [B, L, H]
            mask_code = code_inputs.ne(1)[:, :, None]
            # 沿序列长度维度求和后除以有效 Token 数量，形状变为: [B, H]
            output_org = (output_org * mask_code).sum(1) / code_inputs.ne(1).sum(-1)[:, None]

            return F.normalize(output_org, p=2, dim=1)

        elif nl_inputs is not None:
            # 1. 开启 output_hidden_states=True 获取所有层信息
            output = self.encoder(nl_inputs,
                                  attention_mask=nl_inputs.ne(1),
                                  output_hidden_states=True)

            # 2. 计算基线输出 (output_org): 对最后一层做 Masked Mean Pooling
            output_org = output[0]  # 形状: [B, L, H]
            mask_nl = nl_inputs.ne(1)[:, :, None]
            # 沿序列长度维度求和后除以有效 Token 数量，形状变为: [B, H]
            output_org = (output_org * mask_nl).sum(1) / nl_inputs.ne(1).sum(-1)[:, None]

            output_org = F.normalize(output_org, p=2, dim=1)
            return self._process_context_batched(output_org, context_inputs, levels)

    def _process_context_batched(self, nl_vec, context_inputs, levels):
        package_inputs, function_inputs = context_inputs
        B = package_inputs.shape[0]
        num_funcs = function_inputs.shape[1]
        device = nl_vec.device

        levels_tensor = torch.as_tensor(levels, device=device)
        if levels_tensor.dim() != 2 or levels_tensor.shape != (B, num_funcs):
            raise ValueError(
                f"levels must have shape [B, num_funcs] = [{B}, {num_funcs}], "
                f"but got {tuple(levels_tensor.shape)}"
            )

        # Padding is no longer a graph node.
        real_func_mask = levels_tensor.ne(-1)
        real_batch_idx, real_local_idx = real_func_mask.nonzero(as_tuple=True)
        num_real_funcs = real_batch_idx.numel()

        valid_pkg_mask = package_inputs[:, :, 0].ne(1)
        pkg_batch_idx, pkg_local_idx = valid_pkg_mask.nonzero(as_tuple=True)
        num_valid_pkgs = pkg_batch_idx.numel()

        batched_data = HeteroData()

        with torch.no_grad():
            # Encode only valid packages.
            if num_valid_pkgs > 0:
                valid_package_inputs = package_inputs[pkg_batch_idx, pkg_local_idx]
                package_outputs = self.encoder(
                    valid_package_inputs,
                    attention_mask=valid_package_inputs.ne(1),
                    output_hidden_states=True,
                )[0]
                pkg_valid_lens = valid_package_inputs.ne(1).sum(-1).clamp(min=1)[:, None]
                package_x = (
                    package_outputs * valid_package_inputs.ne(1)[:, :, None]
                ).sum(1) / pkg_valid_lens
                package_x = F.normalize(package_x, p=2, dim=-1)
            else:
                package_x = nl_vec.new_empty((0, nl_vec.size(-1)))

            # Encode only real functions.
            if num_real_funcs > 0:
                valid_function_inputs = function_inputs[real_batch_idx, real_local_idx]
                function_outputs = self.encoder(
                    valid_function_inputs,
                    attention_mask=valid_function_inputs.ne(1),
                    output_hidden_states=True,
                )[0]
                func_valid_lens = valid_function_inputs.ne(1).sum(-1).clamp(min=1)[:, None]
                function_x = (
                    function_outputs * valid_function_inputs.ne(1)[:, :, None]
                ).sum(1) / func_valid_lens
                function_x = F.normalize(function_x, p=2, dim=-1)
            else:
                function_x = nl_vec.new_empty((0, nl_vec.size(-1)))

            # Map original [B, F] function slots to compact graph node ids.
            func_node_map = torch.full(
                (B, num_funcs), -1, dtype=torch.long, device=device
            )
            if num_real_funcs > 0:
                func_node_map[real_batch_idx, real_local_idx] = torch.arange(
                    num_real_funcs, device=device
                )

            # ---------- Query <-> Package ----------
            if num_valid_pkgs > 0:
                package_node_ids = torch.arange(num_valid_pkgs, device=device)
                edge_q_p = torch.stack([pkg_batch_idx, package_node_ids], dim=0)
            else:
                edge_q_p = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['query', 'attends_to', 'package'].edge_index = edge_q_p
            batched_data['package', 'attended_by', 'query'].edge_index = edge_q_p[[1, 0]]

            # ---------- Query <-> real Function ----------
            if num_real_funcs > 0:
                func_node_ids = torch.arange(num_real_funcs, device=device)
                edge_q_f = torch.stack([real_batch_idx, func_node_ids], dim=0)
            else:
                edge_q_f = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['query', 'attends_to', 'function'].edge_index = edge_q_f
            batched_data['function', 'attended_by', 'query'].edge_index = edge_q_f[[1, 0]]

            # ---------- Package <-> real Function ----------
            if num_valid_pkgs > 0 and num_real_funcs > 0:
                same_sample_pf = pkg_batch_idx.unsqueeze(1).eq(real_batch_idx.unsqueeze(0))
                pkg_node_ids, func_node_ids = same_sample_pf.nonzero(as_tuple=True)
                edge_p_f = torch.stack([pkg_node_ids, func_node_ids], dim=0)
            else:
                edge_p_f = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['package', 'in_context_of', 'function'].edge_index = edge_p_f
            batched_data['function', 'context_for', 'package'].edge_index = edge_p_f[[1, 0]]

            # ---------- Local Function <-> Function ----------
            call_adj = (
                (levels_tensor.unsqueeze(2) < levels_tensor.unsqueeze(1))
                & real_func_mask.unsqueeze(2)
                & real_func_mask.unsqueeze(1)
            )
            b_call, src_local, dst_local = call_adj.nonzero(as_tuple=True)
            if b_call.numel() > 0:
                src_node = func_node_map[b_call, src_local]
                dst_node = func_node_map[b_call, dst_local]
                edge_calls = torch.stack([src_node, dst_node], dim=0)
            else:
                edge_calls = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['function', 'calls', 'function'].edge_index = edge_calls
            batched_data['function', 'is_called_by', 'function'].edge_index = edge_calls[[1, 0]]

            # ---------- real Function <-> explicit Hub ----------
            if num_real_funcs > 0:
                func_node_ids = torch.arange(num_real_funcs, device=device)
                f_src = func_node_ids.repeat_interleave(self.num_hubs)
                hub_local = torch.arange(self.num_hubs, device=device).repeat(num_real_funcs)
                hub_dst = (
                    real_batch_idx.repeat_interleave(self.num_hubs) * self.num_hubs
                    + hub_local
                )
                edge_f_h = torch.stack([f_src, hub_dst], dim=0)
            else:
                edge_f_h = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['function', 'gathers_to', 'hub'].edge_index = edge_f_h
            batched_data['hub', 'broadcasts_to', 'function'].edge_index = edge_f_h[[1, 0]]

            # ---------- valid Package <-> explicit Hub ----------
            if num_valid_pkgs > 0:
                package_node_ids = torch.arange(num_valid_pkgs, device=device)
                p_src = package_node_ids.repeat_interleave(self.num_hubs)
                hub_local = torch.arange(self.num_hubs, device=device).repeat(num_valid_pkgs)
                hub_dst = (
                    pkg_batch_idx.repeat_interleave(self.num_hubs) * self.num_hubs
                    + hub_local
                )
                edge_p_h = torch.stack([p_src, hub_dst], dim=0)
            else:
                edge_p_h = torch.empty((2, 0), dtype=torch.long, device=device)
            batched_data['package', 'in_context_of_hub', 'hub'].edge_index = edge_p_h
            batched_data['hub', 'context_for_package', 'package'].edge_index = edge_p_h[[1, 0]]

            # ---------- Query <-> explicit Hub ----------
            # Keep this edge for EVERY sample, matching the old implementation in
            # which Query connected to every function slot, including pseudo-hubs.
            q_ids = torch.arange(B, device=device).repeat_interleave(self.num_hubs)
            hub_local = torch.arange(self.num_hubs, device=device).repeat(B)
            hub_ids = q_ids * self.num_hubs + hub_local
            edge_q_h = torch.stack([q_ids, hub_ids], dim=0)
            batched_data['query', 'attends_to', 'hub'].edge_index = edge_q_h
            batched_data['hub', 'attended_by', 'query'].edge_index = edge_q_h[[1, 0]]

        # Gradient-bearing nodes stay outside no_grad.
        batched_data['query'].x = nl_vec
        batched_data['package'].x = package_x
        batched_data['function'].x = function_x

        # Fixed explicit learnable hubs, independent of padding count.
        hub_x = self.hub_embeddings.unsqueeze(0).expand(B, -1, -1).reshape(
            B * self.num_hubs, -1
        )
        batched_data['hub'].x = hub_x

        context_embs = self.context_gnn_encoder(batched_data)
        fused_vec = self.FusionModule(nl_vec, context_embs)
        return F.normalize(fused_vec, p=2, dim=-1)