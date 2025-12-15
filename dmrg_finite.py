import numpy as np

class TFIM_FiniteDMRG:
    def __init__(self, L, h, chi):
        self.L = L
        self.h = h
        self.chi = chi
        self.J = 1.0
        self.d = 2
        
        # MPS state: テンソルのリスト
        # Site i: (dim_left, d, dim_right)
        self.mps = []
        self._initialize_mps()
        
        # MPO: テンソルのリスト
        self.mpo = []
        self._initialize_mpo()
        
        # 環境ブロック: L[i] と R[i]
        # L[i] はサイト i の左側の環境
        # R[i] はサイト i の右側の環境
        self.L_env = [None] * (L + 1)
        self.R_env = [None] * (L + 1)
        
        self._initialize_env()

    def _initialize_mps(self):
        # ランダムな初期MPS
        # 単純な右正準形式で開始
        chi = self.chi
        d = self.d
        
        current_chi = 1
        for i in range(self.L):
            next_chi = min(chi, current_chi * d, d ** (self.L - 1 - i))
            # ランダムなテンソルを作成
            A = np.random.rand(current_chi, d, next_chi)
            self.mps.append(A)
            current_chi = next_chi
            
        # 初期状態を右正準化して、最初の左スイープを容易にする
        for i in range(self.L - 1, 0, -1):
            M = self.mps[i] # (left, d, right)
            # (left, d*right) にリシェイプ
            shape = M.shape
            M_reshaped = M.reshape(shape[0], shape[1]*shape[2])
            
            # SVDを使用
            U, S, V = np.linalg.svd(M_reshaped, full_matrices=False)
            
            # サイト i の新しいテンソルとして V を保持
            self.mps[i] = V.reshape(-1, d, shape[2])
            
            # U*S をサイト i-1 にプッシュ
            US = U @ np.diag(S)
            M_prev = self.mps[i-1] # (prev_left, d, left)
            # 縮約: M_prev_new = M_prev * US
            self.mps[i-1] = np.tensordot(M_prev, US, axes=([2], [0]))

    def _initialize_mpo(self):
        # TFIM用のMPO
        Sz = np.array([[1.0, 0.0], [0.0, -1.0]])
        Sx = np.array([[0.0, 1.0], [1.0, 0.0]])
        Id = np.eye(2)
        
        # W 行列 (TFIM用は3x3)
        # ( I,  0, 0 )
        # ( Sz, 0, 0 )
        # ( -hSx, -Sz, I ) 
        
        W_bulk = np.zeros((3, 3, 2, 2)) # (Left, Right, PhysUp, PhysDown)
        W_bulk[0, 0] = Id
        W_bulk[1, 0] = Sz
        W_bulk[2, 0] = -self.h * Sx
        W_bulk[2, 1] = -self.J * Sz
        W_bulk[2, 2] = Id
        
        # 境界MPO
        for i in range(self.L):
            if i == 0:
                # 最初のサイト: 最下行のみ
                W = W_bulk[2:3, :, :, :] # (1, 3, d, d)
            elif i == self.L - 1:
                # 最後のサイト: 最初の列のみ
                W = W_bulk[:, 0:1, :, :] # (3, 1, d, d)
            else:
                W = W_bulk
            self.mpo.append(W)

    def _initialize_env(self):
        # L[0] はダミースカラー 1
        self.L_env[0] = np.ones((1, 1, 1))
        # R[L] はダミースカラー 1
        self.R_env[self.L] = np.ones((1, 1, 1))
        
        # R環境を右から左へ構築 (状態が右正準系に近いので)
        for i in range(self.L - 1, 0, -1):
            self._update_R(i)

    def _update_L(self, i):
        # L[i] から L[i+1] を計算
        # L[i+1] = L[i] * A[i] * W[i] * A[i]^*
        L_prev = self.L_env[i] 
        A = self.mps[i]        
        W = self.mpo[i]        
        
        # 1. L * A_ket
        T1 = np.tensordot(L_prev, A, axes=([2], [0])) 
        
        # 2. T1 * W
        T2 = np.tensordot(T1, W, axes=([1, 2], [0, 2])) # (b, k', w', d')
        
        # 3. T2 * A_bra*
        L_next = np.tensordot(T2, np.conj(A), axes=([0, 3], [0, 1])) # (k', w', b')
        
        # 並べ替え (bra, mpo, ket) => (b', w', k')
        L_next = L_next.transpose(2, 1, 0)
        self.L_env[i+1] = L_next

    def _update_R(self, i):
        # R[i+1] から R[i] を計算
        R_next = self.R_env[i+1] 
        A = self.mps[i]
        W = self.mpo[i]
        
        # 1. R * A_ket
        T1 = np.tensordot(R_next, A, axes=([2], [2])) # (b, w, k', d)
        
        # 2. T1 * W
        T2 = np.tensordot(T1, W, axes=([1, 3], [1, 2])) # (b, k', w', d')
        
        # 3. T2 * A_bra*
        R_prev = np.tensordot(T2, np.conj(A), axes=([0, 3], [2, 1])) # (k', w', b')
        
        # 並べ替え
        R_prev = R_prev.transpose(2, 1, 0)
        self.R_env[i] = R_prev

    def run(self, sweeps=5):
        min_E = 0
        for s in range(sweeps):
            # 右スイープ
            for i in range(self.L - 1):
                 min_E = self._optimize_two_site(i, direction='right')
            # 左スイープ
            for i in range(self.L - 2, -1, -1):
                 min_E = self._optimize_two_site(i, direction='left')
        
        # 最後の最適化ステップで得られたエネルギーを返す
        return min_E / self.L # エネルギー密度

    def _optimize_two_site(self, i, direction='right'):
        # サイト i と i+1 の間の結合を最適化
        L_block = self.L_env[i]
        R_block = self.R_env[i+2]
        
        W1 = self.mpo[i]
        W2 = self.mpo[i+1]
        
        A1 = self.mps[i] 
        A2 = self.mps[i+1] 
        
        # Theta テンソルの形成
        theta = np.tensordot(A1, A2, axes=([2], [0])) 
        
        # Lanczos用の Heff * v 関数
        def heff_matvec(v_flat):
            shape = theta.shape
            v = v_flat.reshape(shape)
            
            # 縮約:
            # 1. L * v
            # L(b, w1, k) * v(k, d1, d2, k') -> T1(b, w1, d1, d2, k')
            T1 = np.tensordot(L_block, v, axes=([2], [0]))
            
            # 2. T1 * W1
            T2 = np.tensordot(T1, W1, axes=([1, 2], [0, 2])) # (b, d2, k', w2, d1')
            
            # 3. T2 * W2
            T3 = np.tensordot(T2, W2, axes=([3, 1], [0, 2])) # (b, k', d1', w3, d2')
            
            # 4. T3 * R
            res = np.tensordot(T3, R_block, axes=([1, 3], [2, 1])) 
            
            return res.ravel()
            
        # Lanczos / Eigsh (固有値解法)
        from scipy.sparse.linalg import eigsh, LinearOperator
        
        dim = theta.size
        # 初期推定 (現在のtheta)
        v0 = theta.ravel()
        
        op = LinearOperator((dim, dim), matvec=heff_matvec)
        # 最低固有値のみ計算
        vals, vecs = eigsh(op, k=1, which='SA', v0=v0)
        
        ground_energy = vals[0]
        theta_new = vecs[:, 0].reshape(theta.shape)
        
        # SVD と 切断
        shape = theta_new.shape
        mat = theta_new.transpose(0, 1, 2, 3).reshape(shape[0]*shape[1], shape[2]*shape[3])
        
        U, S, V = np.linalg.svd(mat, full_matrices=False)
        
        # 切断
        target_chi = self.chi
        keep = min(target_chi, len(S))
        keep = min(keep, sum(S > 1e-12)) # ゼロ固有値を防止
        
        U = U[:, :keep]
        S = S[:keep]
        V = V[:keep, :]
        
        # MPSテンソルの更新
        if direction == 'right':
            # A1_new = U
            self.mps[i] = U.reshape(shape[0], shape[1], keep)
            
            # A2_new = S * V
            SV = np.diag(S) @ V
            self.mps[i+1] = SV.reshape(keep, shape[2], shape[3])
            
            # 次のステップ (i+1) のために L環境を更新
            self._update_L(i)
            
        else: # left
            # A2_new = V
            self.mps[i+1] = V.reshape(keep, shape[2], shape[3])
            
            # A1_new = U * S
            US = U @ np.diag(S)
            self.mps[i] = US.reshape(shape[0], shape[1], keep)
            
            # 次のステップ (i-1 -> 次のイテレーション) のために R環境を更新
            # 正しくは次の結合 (i-1, i) のために R[i+1] (元R[i]の位置) を更新する必要がある。
            # update_R(i+1) は sites i+1..L-1 のブロック（右環境）を更新する。
            # 引数は「更新するサイトインデックス」なので、i+1 のサイトを含めた右環境を作るには
            # R[i+1] を計算する。
            self._update_R(i+1)
            
        return ground_energy
        
    def exact_energy(self):
        # 有限系 TFIM の厳密解 (自由フェルミオン・ボゴリューボフ変換)
        N = self.L
        h = self.h
        J = self.J
        
        # 行列の構築 (Lieb, Schultz, Mattis)
        A = np.zeros((N,N))
        B = np.zeros((N,N))
        
        for i in range(N):
            A[i,i] = -h
        for i in range(N-1):
            A[i, i+1] = -J/2
            A[i+1, i] = -J/2
            
            B[i, i+1] = -J/2
            B[i+1, i] = J/2
            
        M_block = np.block([[A, B], [-B, -A]])
        w = np.linalg.eigvals(M_block)
        
        # 基底状態エネルギーは負の固有値の和 (あるいは -0.5 * sum(|w|))
        return -0.5 * np.sum(np.abs(w)) / N 

