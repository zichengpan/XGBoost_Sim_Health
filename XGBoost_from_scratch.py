import pandas as pd
import numpy as np

def sigmoid(x):
    x_clipped = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x_clipped))

def logit(p):
    epsilon = 1e-9
    p_clipped = np.clip(p, epsilon, 1 - epsilon)
    return np.log(p_clipped / (1 - p_clipped))

class DecisionNode:
    def __init__(self, is_leaf=False, leaf_value=None, split_feature=None,
                 split_value=None, left_child=None, right_child=None):
        self.is_leaf = is_leaf
        self.leaf_value = leaf_value
        self.split_feature = split_feature
        self.split_value = split_value
        self.left_child = left_child
        self.right_child = right_child

class SimpleXGBoost:
    def __init__(self, n_estimators=50, max_depth=4, learning_rate=0.1,
                 lambda_reg=1.0, gamma_reg=0.1, min_samples_leaf=5):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.lambda_reg = lambda_reg
        self.gamma_reg = gamma_reg
        self.min_samples_leaf = min_samples_leaf

        self.trees_ = []
        self.base_pred_raw_ = None
        self.feature_means_ = {}
        self.feature_modes_ = {}
        self.ohe_columns_ = []
        self.categorical_features_ = []

    def _preprocess(self, X, is_training=True):
        X_processed = X.copy()

        if is_training:
            self.categorical_features_ = X_processed.select_dtypes(include=['object', 'category']).columns

        for col in X_processed.columns:
            if col in self.categorical_features_:
                if is_training:
                    mode = X_processed[col].mode()[0]
                    self.feature_modes_[col] = mode
                else:
                    mode = self.feature_modes_.get(col, X_processed[col].mode()[0])
                X_processed[col] = X_processed[col].fillna(mode)
            else:
                if is_training:
                    mean = X_processed[col].mean()
                    self.feature_means_[col] = mean
                else:
                    mean = self.feature_means_.get(col, X_processed[col].mean())
                X_processed[col] = X_processed[col].fillna(mean)

        X_processed = pd.get_dummies(X_processed, columns=self.categorical_features_, dtype=int)

        if is_training:
            self.ohe_columns_ = X_processed.columns
        else:
            for col in self.ohe_columns_:
                if col not in X_processed.columns:
                    X_processed[col] = 0
            X_processed = X_processed[self.ohe_columns_]

        return X_processed

    def _calculate_gain(self, G, H, G_L, H_L, G_R, H_R):
        parent_score = (G**2) / (H + self.lambda_reg)
        left_score = (G_L**2) / (H_L + self.lambda_reg)
        right_score = (G_R**2) / (H_R + self.lambda_reg)
        gain = 0.5 * (left_score + right_score - parent_score)
        return gain - self.gamma_reg

    def _calculate_leaf_value(self, G_node, H_node):
        return -G_node / (H_node + self.lambda_reg)

    def _find_best_split(self, X, G, H):
        best_gain = -np.inf
        best_feature_idx = None
        best_split_value = None

        n_samples, n_features = X.shape
        G_parent = np.sum(G)
        H_parent = np.sum(H)

        if n_samples < self.min_samples_leaf * 2:
            return None, None, -np.inf

        for f_idx in range(n_features):
            feature_values = X[:, f_idx]
            unique_values = np.unique(feature_values)

            if len(unique_values) == 1:
                continue

            for split_value in unique_values:
                left_mask = feature_values <= split_value
                right_mask = feature_values > split_value

                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue

                G_L, H_L = np.sum(G[left_mask]), np.sum(H[left_mask])
                G_R, H_R = np.sum(G[right_mask]), np.sum(H[right_mask])

                gain = self._calculate_gain(G_parent, H_parent, G_L, H_L, G_R, H_R)

                if gain > best_gain:
                    best_gain = gain
                    best_feature_idx = f_idx
                    best_split_value = split_value

        return best_feature_idx, best_split_value, best_gain

    def _build_tree(self, X, G, H, current_depth):
        if current_depth >= self.max_depth:
            leaf_value = self._calculate_leaf_value(np.sum(G), np.sum(H))
            return DecisionNode(is_leaf=True, leaf_value=leaf_value)

        best_feature_idx, best_split_value, best_gain = self._find_best_split(X, G, H)

        if best_gain <= 0:
            leaf_value = self._calculate_leaf_value(np.sum(G), np.sum(H))
            return DecisionNode(is_leaf=True, leaf_value=leaf_value)

        left_mask = X[:, best_feature_idx] <= best_split_value
        right_mask = X[:, best_feature_idx] > best_split_value

        left_child = self._build_tree(X[left_mask], G[left_mask], H[left_mask], current_depth + 1)
        right_child = self._build_tree(X[right_mask], G[right_mask], H[right_mask], current_depth + 1)

        return DecisionNode(
            is_leaf=False,
            split_feature=best_feature_idx,
            split_value=best_split_value,
            left_child=left_child,
            right_child=right_child
        )

    def fit(self, X_df, y_df):
        self.trees_ = []
        X = self._preprocess(X_df, is_training=True)
        y = y_df.values
        X_np = X.values

        avg_outcome = np.mean(y)
        self.base_pred_raw_ = logit(avg_outcome)
        raw_predictions = np.full(shape=y.shape, fill_value=self.base_pred_raw_)

        for i in range(self.n_estimators):
            pred_proba = sigmoid(raw_predictions)
            G = pred_proba - y
            H = pred_proba * (1 - pred_proba)

            tree = self._build_tree(X_np, G, H, current_depth=0)
            self.trees_.append(tree)

            current_tree_corrections = self.predict_tree(X_np, tree)
            raw_predictions += self.learning_rate * current_tree_corrections

            if (i + 1) % 10 == 0:
                print(f"Built {i+1}/{self.n_estimators} trees")
            
    def predict_tree(self, X_np, tree):
        predictions = np.zeros(X_np.shape[0])

        for i in range(X_np.shape[0]):
            sample = X_np[i]
            node = tree

            while not node.is_leaf:
                if sample[node.split_feature] <= node.split_value:
                    node = node.left_child
                else:
                    node = node.right_child

            predictions[i] = node.leaf_value

        return predictions

    def predict_proba(self, X_df):
        X = self._preprocess(X_df, is_training=False)
        X_np = X.values
        raw_predictions = np.full(shape=X_np.shape[0], fill_value=self.base_pred_raw_)

        for tree in self.trees_:
            tree_corrections = self.predict_tree(X_np, tree)
            raw_predictions += self.learning_rate * tree_corrections

        return sigmoid(raw_predictions)

    def predict(self, X_df, threshold=0.5):
        probabilities = self.predict_proba(X_df)
        return (probabilities >= threshold).astype(int)


if __name__ == "__main__":
    data = pd.read_csv("sim_interview_dataset.csv")

    X = data.drop(columns=['outcome'])
    y = data['outcome']

    split_idx = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}\n")

    model = SimpleXGBoost(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        lambda_reg=1.0,
        gamma_reg=0.1,
        min_samples_leaf=5
    )

    model.fit(X_train, y_train)
    print("\nTraining complete\n")

    preds = model.predict(X_test)
    pred_proba = model.predict_proba(X_test)

    accuracy = np.mean(preds == y_test.values)
    print(f"Test Accuracy: {accuracy:.4f}")

    print("\nFirst 10 predictions:")
    print("Actual | Predicted | Probability")
    for i in range(10):
        print(f"{y_test.iloc[i]:4d} | {preds[i]:4d} | {pred_proba[i]:11.4f}")
