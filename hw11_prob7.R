# MA 770 - Problem Set 11, Problem 7
# Evan Dugas
# ML Packages: SVM on random data
#
# Rule being learned: y = sign(sum of entries of x).
# The ideal separating hyperplane is {x : 1^T x = 0}, i.e. w = (1,...,1), b = 0.

# install.packages("e1071")  # uncomment if not installed
suppressPackageStartupMessages(library(e1071))

set.seed(1)

# ---------------------------------------------------------------
# Helper: build (X, y) of size n x p with y = sign(sum of row)
# ---------------------------------------------------------------
make_data <- function(n, p = 50) {
    X <- matrix(runif(n * p, min = -0.5, max = 0.5), nrow = n, ncol = p)
    y <- ifelse(rowSums(X) >= 0, 1, -1)
    list(X = X, y = factor(y, levels = c(-1, 1)))
}

# ---------------------------------------------------------------
# (a) Train SVM on D = {(x_i, y_i)}, i=1..50, p=50, linear kernel
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(a) Train linear SVM on 50 x 50 training set D\n")
cat("==============================================\n")

train <- make_data(n = 50, p = 50)
svm_fit <- svm(x = train$X, y = train$y, kernel = "linear", scale = FALSE)
cat("Training accuracy =",
    mean(predict(svm_fit, train$X) == train$y), "\n")
cat("# support vectors =", svm_fit$tot.nSV, "\n")

# recover w = sum_i (alpha_i * y_i) * x_i  and  b = -rho
w_hat <- as.numeric(t(svm_fit$coefs) %*% svm_fit$SV)
b_hat <- -svm_fit$rho
# e1071's sign convention depends on factor-level order; flip so that
# sign(w_hat . x + b_hat) matches predict() (i.e. w_hat points toward +1).
if (mean((train$X %*% w_hat + b_hat)[train$y == 1]) < 0) {
    w_hat <- -w_hat; b_hat <- -b_hat
}
cat("||w_hat|| =", sqrt(sum(w_hat^2)), "\n")
cat("b_hat     =", b_hat, "\n")
cos_sim <- sum(w_hat) / (sqrt(sum(w_hat^2)) * sqrt(length(w_hat)))
cat("cos(w_hat, (1,...,1)) =", cos_sim, "\n\n")
# w_hat should be nearly parallel to (1,1,...,1) (cos ~ 1) and b_hat near 0.

# ---------------------------------------------------------------
# (b) 2D illustration: repeat with p = 2 and plot the hyperplane
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(b) 2D version: ideal hyperplane is x1 + x2 = 0\n")
cat("==============================================\n")

train2 <- make_data(n = 50, p = 2)
svm2 <- svm(x = train2$X, y = train2$y, kernel = "linear", scale = FALSE)
w2 <- as.numeric(t(svm2$coefs) %*% svm2$SV)
b2 <- -svm2$rho
cat("w2 =", w2, "  b2 =", b2, "\n")
cat("Ideal hyperplane: x1 + x2 = 0 (slope -1 through origin)\n\n")

png("hw11_prob7_hyperplane_2d.png", width = 800, height = 800)
plot(train2$X, col = ifelse(train2$y == 1, "red", "blue"),
     pch = 19, xlab = "x1", ylab = "x2",
     main = "2D SVM: ideal hyperplane x1 + x2 = 0",
     xlim = c(-0.5, 0.5), ylim = c(-0.5, 0.5), asp = 1)
abline(a = 0, b = -1, lwd = 2, lty = 2)                    # ideal: x1+x2=0
abline(a = -b2 / w2[2], b = -w2[1] / w2[2], lwd = 2, col = "darkgreen")
legend("topright",
       legend = c("y = +1", "y = -1", "ideal x1+x2=0", "SVM fit"),
       col = c("red", "blue", "black", "darkgreen"),
       pch = c(19, 19, NA, NA), lty = c(NA, NA, 2, 1), lwd = 2)
invisible(dev.off())
cat("Saved 2D plot to hw11_prob7_hyperplane_2d.png\n\n")

# ---------------------------------------------------------------
# (c) Test on a new 50 x 50 matrix X1, labels Y1, data d1
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(c) Test SVM on fresh 50 x 50 matrix X1\n")
cat("==============================================\n")

test <- make_data(n = 50, p = 50)
X1 <- test$X; Y1 <- test$y
pred <- predict(svm_fit, X1)
cat("First 10 predictions vs truth:\n")
print(data.frame(truth = Y1[1:10], pred = pred[1:10]))
cat("\n")

# ---------------------------------------------------------------
# (d) Confusion matrix  [TP FP; TN FN]
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(d) Confusion matrix\n")
cat("==============================================\n")

confusion_matrix <- function(truth, pred) {
    TP <- sum(pred ==  1 & truth ==  1)   # predicted +1, truly +1
    FP <- sum(pred ==  1 & truth == -1)   # predicted +1, truly -1
    TN <- sum(pred == -1 & truth == -1)   # predicted -1, truly -1
    FN <- sum(pred == -1 & truth ==  1)   # predicted -1, truly +1
    M <- matrix(c(TP, TN, FP, FN), nrow = 2, ncol = 2,
                dimnames = list(c("pred +1", "pred -1"),
                                c("truth +1", "truth -1")))
    M
}
cm <- confusion_matrix(Y1, pred)
print(cm)
cat("\n")

# ---------------------------------------------------------------
# (e) Accuracy A = (TP + TN) / n
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(e) Test accuracy\n")
cat("==============================================\n")
TP <- cm["pred +1", "truth +1"]; TN <- cm["pred -1", "truth -1"]
cat("Accuracy =", (TP + TN) / length(Y1), "\n\n")

# ---------------------------------------------------------------
# (f) Shrink training set: n = 25, 10, 5
# ---------------------------------------------------------------
cat("==============================================\n")
cat("(f) Effect of reducing training set size\n")
cat("==============================================\n")

run_experiment <- function(n_train, n_test = 50, p = 50, reps = 20) {
    accs <- numeric(reps)
    for (r in seq_len(reps)) {
        tr <- make_data(n_train, p)
        te <- make_data(n_test,  p)
        # svm() needs at least two classes in training labels; retry if degenerate
        if (length(unique(tr$y)) < 2) { accs[r] <- NA; next }
        fit <- svm(x = tr$X, y = tr$y, kernel = "linear", scale = FALSE)
        accs[r] <- mean(predict(fit, te$X) == te$y)
    }
    accs
}

for (n_train in c(50, 25, 10, 5)) {
    accs <- run_experiment(n_train)
    cat(sprintf("n_train = %2d : mean test acc = %.3f  (sd = %.3f, over %d reps)\n",
                n_train, mean(accs, na.rm = TRUE), sd(accs, na.rm = TRUE), length(accs)))
}

cat("\nAs n_train shrinks, the SVM sees too few examples to pin down all 50\n")
cat("coordinates of w, so the estimated hyperplane drifts from the ideal\n")
cat("direction (1,...,1)/sqrt(50) and test accuracy decays toward chance (0.5).\n")
