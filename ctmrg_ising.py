import numpy as np

class Ising2D_CTMRG:
    def __init__(self, T, chi):
        self.T = T
        self.chi = chi
        self.beta = 1.0 / T
        self.W = self._create_local_tensor()
        self.C = None # Corner テンソル
        self.T_tens = None # Transfer テンソル
        self._initialize_environment()
    
    def _create_local_tensor(self):
        # Ising インデックス: 0 -> +1, 1 -> -1
        # ボルツマン重み
        
        # 標準的な分解 M = U S V. M_ij = exp(K si sj).
        K = self.beta
        M = np.array([[np.exp(K), np.exp(-K)], [np.exp(-K), np.exp(K)]])
        w, v = np.linalg.eigh(M)
        
        # M = P D P^T. sqrt(M) = P sqrt(D) P^T
        sqrt_M = v @ np.diag(np.sqrt(w)) @ v.T
        
        # テンソル W は4つの足を持つ頂点に対応
        # W_abcd = sum_s (M^1/2)_sa (M^1/2)_sb (M^1/2)_sc (M^1/2)_sd
        
        W = np.zeros((2, 2, 2, 2))
        for s in [0, 1]: # 物理スピン
             # 各足への寄与
             vec = sqrt_M[s, :]
             # 外積
             W += np.einsum('a,b,c,d->abcd', vec, vec, vec, vec)
             
        return W

    def _initialize_environment(self):
        # ランダムな初期環境
        d = 2 
        chi = self.chi
        # Corner C: chi x chi
        self.C = np.random.rand(chi, chi)
        # Transfer T: chi x chi x d
        # d は W のボンド次元 (=2)
        self.T_tens = np.random.rand(chi, chi, d)
        
        # 正規化
        self.C /= np.max(np.abs(self.C))
        self.T_tens /= np.max(np.abs(self.T_tens))

    def step(self):
        # CTMRG ステップ (左移動)
        # 1. C - T - T - W を縮約して拡張された Corner を形成
        # Corner:      C -- T_top
        #              |    |
        #              T_left -- W
        
        chi = self.chi
        d = 2
        
        # C (a, b)
        # T (b, g, i)  [Top]
        # T (d, a, j)  [Left]
        # W (j, i, k, l) [Left, Top, Right, Bottom]
        
        # C と T (Top) を縮約 -> CT1 (a, g, i)
        CT1 = np.tensordot(self.C, self.T_tens, axes=([1], [0])) 
        
        # CT1 と T (Left) を縮約 -> CT1T2 (g, i, d, j)
        CT1T2 = np.tensordot(CT1, self.T_tens, axes=([0], [1]))
        
        # W (j, i, k, l) と縮約 (i, j について)
        C_enlarged = np.tensordot(CT1T2, self.W, axes=([1, 3], [1, 0])) 
        
        # 並べ替え (d, l, g, k)
        C_enlarged = C_enlarged.transpose(1, 3, 0, 2) 
        dim_large = chi * d
        C_enlarged = C_enlarged.reshape(dim_large, dim_large)
        
        # SVD による切断
        U, S, V = np.linalg.svd(C_enlarged)
        
        # 切断
        new_chi = min(chi, dim_large)
        P = U[:, :new_chi] # プロジェクター (chi*d, new_chi)
        
        # Corner の更新 (特異値の対角行列)
        self.C = np.diag(S[:new_chi])
        self.C /= np.max(self.C)
        
        # Transfer テンソルの更新
        # T_new = P^T * (T * W) * P
        
        T = self.T_tens # (chi, chi, d)
        W = self.W      # (2, 2, 2, 2)
        
        # T_down (2) と W_up (1) を縮約
        TW = np.tensordot(T, W, axes=([2], [1])) # (l, r, w_l, w_r, w_d)
        
        # (T_left, W_left, T_right, W_right, W_down) に並べ替え
        TW = TW.transpose(0, 2, 1, 3, 4)
        dim_large = chi * d
        TW = TW.reshape(dim_large, dim_large, d)
        
        # プロジェクター P を適用
        T_new = np.tensordot(P.T, TW, axes=([1], [0])) # (new_chi, dim_large, d)
        T_new = np.tensordot(T_new, P, axes=([1], [0])) # (new_chi, d, new_chi)
        # (new_chi, new_chi, d) に戻す
        T_new = T_new.transpose(0, 2, 1)
        
        T_new /= np.max(np.abs(T_new))
        self.T_tens = T_new
        
        return S

    def run(self, max_steps=1000, tol=1e-8):
        prev_s = None
        for i in range(max_steps):
            s = self.step()
            # 収束判定のために特異値を正規化
            s_norm = s / s[0]
            if prev_s is not None and len(s_norm) == len(prev_s):
                err = np.linalg.norm(s_norm - prev_s)
                if err < tol:
                    break
            prev_s = s_norm

    # def exact_free_energy(self):
    #     # Onsager の厳密解
    #     pass

    def calculate_free_energy(self):
        # 近似的な分配関数の計算、または磁化の計算
        # ここでは環境テンソルを用いた期待値 <S> の計算を行う
        
        T = self.T_tens
        C = self.C # 対角行列
        C_mat = C 
        
        # Top Row: C - T - C
        CT = np.tensordot(C_mat, T, axes=([1], [0])) # (a, c, u)
        CTC = np.tensordot(CT, C_mat, axes=([1], [0])) # (a, u, d)
        Top = CTC.transpose(0, 2, 1) # (chi, chi, d)
        
        Bot = Top # 対称性より
        
        # 環境 E の構築
        A = np.tensordot(Top, T, axes=([0], [0])) # (b, u, c, l)
        B = np.tensordot(A, T, axes=([0], [0])) # (u, c, l, d, r)
        E = np.tensordot(B, Bot, axes=([1, 3], [0, 1])) # (u, l, r, dwn)
        
        # ノルム (分母)
        norm = np.tensordot(E, self.W, axes=([0, 1, 2, 3], [1, 0, 2, 3]))
        
        # 磁化 M = < S > の計算
        # 演算子 S_op を伴う W を構築
        S_op = np.zeros_like(self.W)
        
        W_S = np.zeros((2, 2, 2, 2))
        
        K = self.beta
        M = np.array([[np.exp(K), np.exp(-K)], [np.exp(-K), np.exp(K)]])
        w, v = np.linalg.eigh(M)
        sqrt_M = v @ np.diag(np.sqrt(w)) @ v.T
        
        for s in [0, 1]:
             spin_val = 1.0 if s==0 else -1.0
             vec = sqrt_M[s, :]
             W_S += spin_val * np.einsum('a,b,c,d->abcd', vec, vec, vec, vec)
             
        mag = np.tensordot(E, W_S, axes=([0, 1, 2, 3], [1, 0, 2, 3]))
        
        return mag / norm
        
    def exact_magnetization(self):
        # 厳密な磁化 M = (1 - (sinh 2B J)^-4 )^1/8
        beta = self.beta
        J = 1.0
        x = np.sinh(2*beta*J)
        if x**4 <= 1:
            return 0.0
        return (1 - x**(-4))**(1/8)

