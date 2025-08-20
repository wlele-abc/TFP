import torch
import torch.nn as nn
import torch.nn.functional as F


class InputModule(nn.Module):
    def __init__(self, node_dim, time_dim, weather_dim, embed_dim):
        super().__init__()
        # 静态图嵌入
        self.static_embed = nn.Embedding(node_dim, embed_dim)

        # 周期性嵌入（小时+星期）
        self.hour_embed = nn.Embedding(24, time_dim // 2)
        self.weekday_embed = nn.Embedding(7, time_dim // 2)

        # 外部因素处理
        self.weather_fc = nn.Linear(weather_dim, embed_dim)

        # 融合层
        self.fusion_fc = nn.Linear(embed_dim * 2 + time_dim, embed_dim)

    def forward(self, traffic_data, weather_data, time_info):
        """
        traffic_data: [B, N, T] 交通流量
        weather_data: [B, T, W] 天气数据
        time_info: [B, T, 2] (hour, weekday)
        """
        B, N, T = traffic_data.shape

        # 静态节点嵌入 [N, D_e]
        static_emb = self.static_embed(torch.arange(N).to(traffic_data.device))

        # 周期性时间嵌入 [B, T, D_t]
        hour_emb = self.hour_embed(time_info[..., 0].long())  # [B, T, D_t//2]
        weekday_emb = self.weekday_embed(time_info[..., 1].long())  # [B, T, D_t//2]
        time_emb = torch.cat([hour_emb, weekday_emb], dim=-1)  # [B, T, D_t]

        # 天气嵌入 [B, T, D_e]
        weather_emb = self.weather_fc(weather_data)  # [B, T, D_e]

        # 扩展&融合
        static_emb = static_emb.unsqueeze(0).unsqueeze(0)  # [1, 1, N, D_e]
        time_emb = time_emb.unsqueeze(2)  # [B, T, 1, D_t]
        weather_emb = weather_emb.unsqueeze(2)  # [B, T, 1, D_e]

        # 特征拼接 [B, T, N, D_e*2 + D_t]
        fused = torch.cat([
            static_emb.expand(B, T, N, -1),
            time_emb.expand(B, T, N, -1),
            weather_emb.expand(B, T, N, -1)
        ], dim=-1)

        # 融合输出 [B, T, N, D_f]
        return self.fusion_fc(fused)  # 动态图初始节点特征


class ADFG(nn.Module):
    def __init__(self, node_dim, embed_dim, k_neighbors=8):
        super().__init__()
        self.k = k_neighbors
        # 动态相关性学习
        self.dynamic_learner = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        # 自适应嵌入矩阵
        self.adaptive_embed = nn.Parameter(torch.randn(node_dim, embed_dim))

    def forward(self, fused_features, static_adj):
        """
        fused_features: [B, T, N, D_f] 融合特征
        static_adj: [N, N] 静态邻接矩阵
        """
        B, T, N, _ = fused_features.shape

        # 动态相关性邻接矩阵
        dyn_adj = torch.zeros(B, T, N, N, device=fused_features.device)
        for b in range(B):
            for t in range(T):
                features = fused_features[b, t]  # [N, D_f]
                # 计算节点特征相似度
                sim_matrix = self.dynamic_learner(
                    torch.cat([
                        features.unsqueeze(1).expand(N, N, -1),
                        features.unsqueeze(0).expand(N, N, -1)
                    ], dim=-1)).squeeze(-1)

                # 稀疏化处理 (top-k邻居)
                topk_val, topk_idx = sim_matrix.topk(self.k, dim=-1)
                mask = torch.zeros_like(sim_matrix).scatter_(-1, topk_idx, 1)
                dyn_adj[b, t] = sim_matrix * mask

        # 自适应嵌入矩阵 [N, N]
        adaptive_adj = torch.matmul(self.adaptive_embed, self.adaptive_embed.T)

        # 动态图融合 [B, T, N, N]
        dynamic_graph = (
                0.6 * F.normalize(dyn_adj, dim=-1) +
                0.3 * static_adj.unsqueeze(0).unsqueeze(0) +
                0.1 * F.normalize(adaptive_adj, dim=-1)
        )
        return dynamic_graph


class GFGCU(nn.Module):
    """门控融合图卷积单元"""

    def __init__(self, in_dim, hid_dim, adj_dim):
        super().__init__()
        # 空间门控
        self.spatial_gate = nn.Linear(in_dim + hid_dim, hid_dim)
        # 时间门控
        self.temporal_gate = nn.Linear(in_dim + hid_dim, hid_dim)
        # 图卷积层
        self.graph_conv = nn.Linear(in_dim * adj_dim, hid_dim)

    def forward(self, x, h, adj):
        """
        x: [B, N, D_i] 当前时刻输入
        h: [B, N, D_h] 前一时刻隐藏状态
        adj: [B, N, N] 动态邻接矩阵
        """
        # 时空门控融合
        combined = torch.cat([x, h], dim=-1)
        z_s = torch.sigmoid(self.spatial_gate(combined))  # 空间门控
        z_t = torch.sigmoid(self.temporal_gate(combined))  # 时间门控

        # 图卷积操作
        support = torch.matmul(adj, x)  # [B, N, D_i]
        agg_feat = self.graph_conv(
            torch.cat([x, support], dim=-1))# 融合自身和邻居信息

        # 门控更新
        new_h = z_t * h + z_s * torch.tanh(agg_feat)
        return new_h


class STFeature(nn.Module):
    """时空特征提取器"""

    def __init__(self, in_dim, hid_dim, num_layers):
        super().__init__()
        self.gfgcu_layers = nn.ModuleList([
            GFGCU(in_dim if i == 0 else hid_dim, hid_dim, 2)
            for i in range(num_layers)
        ])

    def forward(self, features, dynamic_graphs):
        """
        features: [B, T, N, D_f] 输入特征
        dynamic_graphs: [B, T, N, N] 动态图
        """
        B, T, N, _ = features.shape
        hidden_states = torch.zeros(B, N, self.gfgcu_layers[0].hid_dim,
                                    device=features.device)

        all_outputs = []
        for t in range(T):
            x_t = features[:, t]  # [B, N, D_f]
            adj_t = dynamic_graphs[:, t]  # [B, N, N]

            for layer in self.gfgcu_layers:
                hidden_states = layer(x_t, hidden_states, adj_t)

            all_outputs.append(hidden_states.clone())

        return torch.stack(all_outputs, dim=1)  # [B, T, N, D_h]


class DGCPnet(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 输入模块
        self.input_module = InputModule(
            node_dim=config['num_nodes'],
            time_dim=config['time_embed_dim'],
            weather_dim=config['weather_dim'],
            embed_dim=config['embed_dim']
        )

        # 动态图生成
        self.graph_generator = ADFG(
            node_dim=config['num_nodes'],
            embed_dim=config['embed_dim'],
            k_neighbors=config['k_neighbors']
        )

        # 时空特征提取
        self.st_extractor = STFeature(
            in_dim=config['embed_dim'],
            hid_dim=config['hidden_dim'],
            num_layers=config['num_layers']
        )

        # 输出层
        self.output_fc = nn.Linear(config['hidden_dim'], config['pred_len'])

    def forward(self, traffic, weather, time_info, static_adj):
        # 特征融合 [B, T, N, D_f]
        fused = self.input_module(traffic, weather, time_info)

        # 动态图生成 [B, T, N, N]
        dyn_graph = self.graph_generator(fused, static_adj)

        # 时空特征提取 [B, T, N, D_h]
        st_features = self.st_extractor(fused, dyn_graph)

        # 输出预测 [B, N, pred_len]
        last_hidden = st_features[:, -1]  # 取最后时间步
        return self.output_fc(last_hidden).transpose(1, 2)