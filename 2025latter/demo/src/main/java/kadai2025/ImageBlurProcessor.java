package kadai2025;

import java.awt.*;
import java.awt.image.*;

public class ImageBlurProcessor {

    // 猫が写っている部分以外をぼかした画像を生成
    public static BufferedImage blurExceptCat(
            BufferedImage src, CatDetectionResult cat) {

        // 元画像全体をぼかした画像を作成
        BufferedImage blurred = blurImage(src);

        // ぼかした画像に描画するGraphics2Dを取得
        Graphics2D g = blurred.createGraphics();

        // 猫が検出されている場合のみ、猫部分を元画像から復元
        if (cat.detected) {

            // 猫の領域を元画像から切り出す
            BufferedImage catArea = src.getSubimage(
                    Math.max(0, cat.x), // x座標が画像外に出ないよう補正
                    Math.max(0, cat.y), // y座標が画像外に出ないよう補正
                    Math.min(cat.width, src.getWidth() - cat.x),  // 幅の上限を調整
                    Math.min(cat.height, src.getHeight() - cat.y) // 高さの上限を調整
            );

            // 切り出した猫領域を、ぼかした画像の同じ位置に描画
            g.drawImage(catArea, cat.x, cat.y, null);
        }

        // Graphics2Dリソースを解放
        g.dispose();

        return blurred;
    }

    // 画像全体にぼかし処理を適用
    private static BufferedImage blurImage(BufferedImage src) {

        float[] kernel = new float[20 * 20];
        for (int i = 0; i < kernel.length; i++) {
            kernel[i] = 1f / kernel.length; 
        }

        ConvolveOp op = new ConvolveOp(
                new Kernel(20, 20, kernel),
                ConvolveOp.EDGE_NO_OP,
                null
        );

        BufferedImage dst =
                new BufferedImage(src.getWidth(), src.getHeight(), src.getType());

        op.filter(src, dst);

        return dst;
    }
}
