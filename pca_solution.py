"""
Решение домашнего задания по методу главных компонент (PCA)
Применение PCA к данным MNIST
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mnist import load_mnist


class PCA:
    """
    Реализация метода главных компонент (PCA) с нуля
    """
    
    def __init__(self, n_components=None):
        """
        Инициализация PCA
        
        Args:
            n_components: количество главных компонент для сохранения
                         Если None, сохраняются все компоненты
        """
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
    
    def fit(self, X):
        """
        Обучение PCA на данных X
        
        Args:
            X: матрица данных формы (n_samples, n_features)
        """
        # Центрирование данных (вычитание среднего)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # Вычисление ковариационной матрицы
        # Используем формулу: C = (1/(n-1)) * X^T * X
        n_samples = X_centered.shape[0]
        cov_matrix = np.dot(X_centered.T, X_centered) / (n_samples - 1)
        
        # Вычисление собственных значений и собственных векторов
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # Сортировка по убыванию собственных значений
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Сохранение главных компонент
        if self.n_components is not None:
            self.components_ = eigenvectors[:, :self.n_components].T
            self.explained_variance_ = eigenvalues[:self.n_components]
        else:
            self.components_ = eigenvectors.T
            self.explained_variance_ = eigenvalues
        
        # Вычисление доли объясненной дисперсии
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
        return self
    
    def transform(self, X):
        """
        Применение PCA к данным X (проекция на главные компоненты)
        
        Args:
            X: матрица данных формы (n_samples, n_features)
            
        Returns:
            X_transformed: проекция данных на главные компоненты
        """
        if self.components_ is None:
            raise ValueError("PCA не был обучен. Вызовите fit() сначала.")
        
        X_centered = X - self.mean_
        X_transformed = np.dot(X_centered, self.components_.T)
        
        return X_transformed
    
    def fit_transform(self, X):
        """
        Обучение PCA и применение к данным X
        
        Args:
            X: матрица данных формы (n_samples, n_features)
            
        Returns:
            X_transformed: проекция данных на главные компоненты
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X_transformed):
        """
        Обратное преобразование: восстановление данных из проекции
        
        Args:
            X_transformed: проекция данных на главные компоненты
            
        Returns:
            X_reconstructed: восстановленные данные
        """
        if self.components_ is None:
            raise ValueError("PCA не был обучен. Вызовите fit() сначала.")
        
        X_reconstructed = np.dot(X_transformed, self.components_) + self.mean_
        return X_reconstructed


def visualize_pca_results(pca, X_original, X_transformed, labels, n_samples=5):
    """
    Визуализация результатов PCA
    
    Args:
        pca: обученная модель PCA
        X_original: исходные данные
        X_transformed: данные после преобразования PCA
        labels: метки классов
        n_samples: количество примеров для визуализации
    """
    # 1. График объясненной дисперсии
    fig = plt.figure(figsize=(16, 12))
    
    # График накопленной объясненной дисперсии
    ax1 = plt.subplot(3, 3, 1)
    plt.plot(np.cumsum(pca.explained_variance_ratio_))
    plt.xlabel('Количество главных компонент')
    plt.ylabel('Накопленная объясненная дисперсия')
    plt.title('Накопленная объясненная дисперсия')
    plt.grid(True)
    
    # График объясненной дисперсии по компонентам
    ax2 = plt.subplot(3, 3, 2)
    n_show = min(20, len(pca.explained_variance_ratio_))
    plt.bar(range(1, n_show + 1), pca.explained_variance_ratio_[:n_show])
    plt.xlabel('Главная компонента')
    plt.ylabel('Объясненная дисперсия')
    plt.title('Объясненная дисперсия по компонентам (первые 20)')
    plt.grid(True)
    
    # Визуализация главных компонент (отдельная фигура)
    n_components_to_show = min(9, pca.components_.shape[0])
    fig_components = plt.figure(figsize=(12, 4))
    for i in range(n_components_to_show):
        plt.subplot(3, 3, i + 1)
        component = pca.components_[i].reshape(28, 28)
        plt.imshow(component, cmap='gray')
        plt.title(f'PC{i+1}')
        plt.axis('off')
    plt.suptitle('Первые 9 главных компонент')
    plt.tight_layout()
    plt.savefig('pca_components.png', dpi=150, bbox_inches='tight')
    plt.close(fig_components)
    
    # Плейсхолдер в основной фигуре
    ax3 = plt.subplot(3, 3, 3)
    ax3.text(0.5, 0.5, 'Главные компоненты\nсохранены в\npca_components.png', 
             ha='center', va='center', fontsize=12)
    ax3.axis('off')
    
    # Визуализация данных в пространстве первых двух главных компонент
    ax4 = plt.subplot(3, 3, 4)
    scatter = plt.scatter(X_transformed[:, 0], X_transformed[:, 1], 
                         c=labels, cmap='tab10', alpha=0.6, s=2)
    plt.xlabel('Первая главная компонента')
    plt.ylabel('Вторая главная компонента')
    plt.title('Проекция данных на первые 2 главные компоненты')
    plt.colorbar(scatter, label='Класс')
    
    # Визуализация восстановленных изображений (отдельная фигура)
    indices = np.random.choice(len(X_original), n_samples, replace=False)
    fig_recon = plt.figure(figsize=(12, 3 * n_samples))
    for i, idx in enumerate(indices):
        # Восстановление из разного количества компонент
        for j, n_comp in enumerate([10, 50, min(200, X_transformed.shape[1])]):
            if n_comp <= X_transformed.shape[1]:
                pca_partial = PCA(n_components=n_comp)
                pca_partial.fit(X_original)
                X_partial = pca_partial.transform(X_original[idx:idx+1])
                X_reconstructed = pca_partial.inverse_transform(X_partial)
                
                plt.subplot(n_samples, 4, i * 4 + j + 1)
                if i == 0:
                    plt.title(f'{n_comp} компонент')
                plt.imshow(X_reconstructed.reshape(28, 28), cmap='gray')
                plt.axis('off')
        
        # Оригинальное изображение
        plt.subplot(n_samples, 4, i * 4 + 4)
        if i == 0:
            plt.title('Оригинал')
        plt.imshow(X_original[idx].reshape(28, 28), cmap='gray')
        plt.axis('off')
    
    plt.suptitle('Восстановление изображений при разном количестве компонент')
    plt.tight_layout()
    plt.savefig('pca_reconstruction.png', dpi=150, bbox_inches='tight')
    plt.close(fig_recon)
    
    # Плейсхолдер в основной фигуре
    ax5 = plt.subplot(3, 3, 5)
    ax5.text(0.5, 0.5, 'Восстановление\nсохранено в\npca_reconstruction.png', 
             ha='center', va='center', fontsize=12)
    ax5.axis('off')
    
    # Сравнение оригинальных и восстановленных изображений (отдельная фигура)
    n_comp_for_reconstruction = min(50, X_transformed.shape[1])
    pca_recon = PCA(n_components=n_comp_for_reconstruction)
    pca_recon.fit(X_original)
    X_recon_transformed = pca_recon.transform(X_original[:n_samples])
    X_reconstructed = pca_recon.inverse_transform(X_recon_transformed)
    
    fig_compare = plt.figure(figsize=(8, 2 * n_samples))
    for i in range(n_samples):
        # Оригинал
        plt.subplot(n_samples, 2, i * 2 + 1)
        if i == 0:
            plt.title('Оригинал')
        plt.imshow(X_original[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
        
        # Восстановленное
        plt.subplot(n_samples, 2, i * 2 + 2)
        if i == 0:
            plt.title(f'Восстановлено ({n_comp_for_reconstruction} компонент)')
        plt.imshow(X_reconstructed[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('pca_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig_compare)
    
    # Плейсхолдер в основной фигуре
    ax6 = plt.subplot(3, 3, 6)
    ax6.text(0.5, 0.5, 'Сравнение\nсохранено в\npca_comparison.png', 
             ha='center', va='center', fontsize=12)
    ax6.axis('off')
    
    # Дополнительные графики
    # 3D визуализация первых трех компонент
    ax7 = plt.subplot(3, 3, 7, projection='3d')
    scatter = ax7.scatter(X_transformed[:, 0], X_transformed[:, 1], X_transformed[:, 2],
                         c=labels, cmap='tab10', alpha=0.6, s=2)
    ax7.set_xlabel('PC1')
    ax7.set_ylabel('PC2')
    ax7.set_zlabel('PC3')
    ax7.set_title('3D проекция (первые 3 компоненты)')
    
    # График качества восстановления в зависимости от количества компонент
    ax8 = plt.subplot(3, 3, 8)
    n_comp_range = [10, 20, 50, 100, 200]
    mse_values = []
    sample_idx = 0
    sample_image = X_original[sample_idx:sample_idx+1]
    
    for n_comp in n_comp_range:
        if n_comp <= X_transformed.shape[1]:
            pca_partial = PCA(n_components=n_comp)
            pca_partial.fit(X_original)
            sample_transformed = pca_partial.transform(sample_image)
            sample_reconstructed = pca_partial.inverse_transform(sample_transformed)
            mse = np.mean((sample_image - sample_reconstructed) ** 2)
            mse_values.append(mse)
        else:
            mse_values.append(None)
    
    valid_indices = [i for i, v in enumerate(mse_values) if v is not None]
    valid_n_comp = [n_comp_range[i] for i in valid_indices]
    valid_mse = [mse_values[i] for i in valid_indices]
    
    plt.plot(valid_n_comp, valid_mse, marker='o')
    plt.xlabel('Количество компонент')
    plt.ylabel('MSE восстановления')
    plt.title('Качество восстановления')
    plt.grid(True)
    
    # Информационная панель
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    info_text = f"""
    Статистика PCA:
    
    Исходная размерность: {X_original.shape[1]}
    Размерность после PCA: {X_transformed.shape[1]}
    Сжатие: {X_original.shape[1] / X_transformed.shape[1]:.1f}x
    
    Объясненная дисперсия:
    • Первые 10: {np.sum(pca.explained_variance_ratio_[:10]):.2%}
    • Первые 50: {np.sum(pca.explained_variance_ratio_[:50]):.2%}
    • Все {X_transformed.shape[1]}: {np.sum(pca.explained_variance_ratio_):.2%}
    """
    ax9.text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center',
             family='monospace')
    
    plt.tight_layout()
    plt.savefig('pca_results.png', dpi=150, bbox_inches='tight')
    print("Результаты сохранены в файлы:")
    print("  - pca_results.png (основные графики)")
    print("  - pca_components.png (главные компоненты)")
    print("  - pca_reconstruction.png (восстановление)")
    print("  - pca_comparison.png (сравнение)")
    plt.show()


def main():
    """
    Основная функция для демонстрации работы PCA на данных MNIST
    """
    print("Загрузка данных MNIST...")
    train, validation, test = load_mnist()
    
    train_images, train_labels = train
    test_images, test_labels = test
    
    # Преобразование изображений в векторы
    # MNIST изображения имеют размер 28x28 = 784 пикселя
    print(f"Форма обучающих данных: {train_images.shape}")
    print(f"Форма тестовых данных: {test_images.shape}")
    
    # Используем подмножество данных для ускорения вычислений
    n_train_samples = 10000
    n_test_samples = 1000
    
    X_train = train_images[:n_train_samples].reshape(n_train_samples, -1).astype(np.float32)
    y_train = train_labels[:n_train_samples]
    X_test = test_images[:n_test_samples].reshape(n_test_samples, -1).astype(np.float32)
    y_test = test_labels[:n_test_samples]
    
    print(f"\nИспользуем {n_train_samples} обучающих образцов")
    print(f"Размерность исходных данных: {X_train.shape[1]} признаков")
    
    # Применение PCA
    n_components = 200  # Количество главных компонент для сохранения
    print(f"\nПрименение PCA с {n_components} главными компонентами...")
    
    pca = PCA(n_components=n_components)
    X_train_transformed = pca.fit_transform(X_train)
    X_test_transformed = pca.transform(X_test)
    
    print(f"Размерность после PCA: {X_train_transformed.shape[1]} признаков")
    print(f"Сжатие: {X_train.shape[1] / X_train_transformed.shape[1]:.2f}x")
    
    # Вывод статистики
    print("\n=== Статистика PCA ===")
    print(f"Объясненная дисперсия (первые 10 компонент):")
    for i in range(min(10, len(pca.explained_variance_ratio_))):
        print(f"  PC{i+1}: {pca.explained_variance_ratio_[i]:.4f} "
              f"({pca.explained_variance_ratio_[i]*100:.2f}%)")
    
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    print(f"\nНакопленная объясненная дисперсия:")
    print(f"  Первые 10 компонент: {cumulative_variance[9]:.4f} ({cumulative_variance[9]*100:.2f}%)")
    print(f"  Первые 50 компонент: {cumulative_variance[49]:.4f} ({cumulative_variance[49]*100:.2f}%)")
    print(f"  Первые 100 компонент: {cumulative_variance[99]:.4f} ({cumulative_variance[99]*100:.2f}%)")
    print(f"  Все {n_components} компонент: {cumulative_variance[-1]:.4f} ({cumulative_variance[-1]*100:.2f}%)")
    
    # Визуализация результатов
    print("\nСоздание визуализаций...")
    visualize_pca_results(pca, X_train, X_train_transformed, y_train, n_samples=5)
    
    # Демонстрация восстановления
    print("\n=== Демонстрация восстановления изображений ===")
    sample_idx = 0
    sample_image = X_train[sample_idx:sample_idx+1]
    
    for n_comp in [10, 50, 100, 200]:
        if n_comp <= n_components:
            pca_partial = PCA(n_components=n_comp)
            pca_partial.fit(X_train)
            sample_transformed = pca_partial.transform(sample_image)
            sample_reconstructed = pca_partial.inverse_transform(sample_transformed)
            
            mse = np.mean((sample_image - sample_reconstructed) ** 2)
            print(f"  {n_comp:3d} компонент: MSE = {mse:.4f}, "
                  f"объясненная дисперсия = {np.sum(pca_partial.explained_variance_ratio_):.4f}")
    
    print("\nГотово!")


if __name__ == "__main__":
    main()

