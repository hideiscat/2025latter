package kadai2025;

import ai.onnxruntime.*;

import java.awt.*;
import java.awt.image.BufferedImage;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Map;

public class YoloV8CatDetector {

    // YOLOv8 の入力画像サイズ（640×640 固定）
    static final int INPUT_SIZE = 640;

    // YOLOv8 のクラスID：15 が「cat（猫）」
    static final int CAT_CLASS_ID = 15;

    // 猫と判定するための信頼度の下限値
    static final float SCORE_THRESHOLD = 0.5f;

    private final OrtEnvironment env;

    private final OrtSession session;

    // YOLOv8のONNXモデルを読み込んで初期化
    public YoloV8CatDetector(String modelPath) throws OrtException {
        env = OrtEnvironment.getEnvironment();
        session = env.createSession(modelPath, new OrtSession.SessionOptions());
    }

    // 画像を入力として猫の位置を検出し、結果を返す
    public CatDetectionResult detect(BufferedImage original) throws OrtException {

        // アスペクト比を保ったまま 640×640 に変換（レターボックス）
        LetterboxResult lb = letterbox(original);

        // 画像をYOLOv8用のfloat配列に変換
        float[] inputData = preprocess(lb.image);

        // 入力データをONNX Tensorに変換する
        // Javaの配列やバッファを、ONNX Runtimeが理解できるTensor（多次元配列）に変換
        OnnxTensor tensor = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(inputData),
                new long[]{1, 3, INPUT_SIZE, INPUT_SIZE}
        );

        // モデルへ入力するためのMapを作成
        Map<String, OnnxTensor> inputs =
                Collections.singletonMap("images", tensor);

        // YOLOv8による推論を実行する
        OrtSession.Result result = session.run(inputs);

        // 推論結果を取得
        float[][][] output = (float[][][]) result.get(0).getValue();

        // 検出結果を格納
        CatDetectionResult detection = new CatDetectionResult();

        // 検出候補の数
        int detections = output[0][0].length;

        // 各検出候補について処理
        for (int i = 0; i < detections; i++) {

            // YOLOv8出力の中心座標と幅・高さ（正規化）
            float cx = output[0][0][i];
            float cy = output[0][1][i];
            float w  = output[0][2][i];
            float h  = output[0][3][i];

            // 最も確率が高いクラスID
            int bestClass = -1;

            // そのクラスの信頼度
            float bestScore = 0;

            // 80クラス分の確率を比較し、最大のものを探す
            for (int c = 0; c < 80; c++) {
                float score = output[0][4 + c][i];
                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }

            // 猫であり、かつ信頼度が基準を超えている場合のみ採用
            if (bestClass == CAT_CLASS_ID && bestScore > SCORE_THRESHOLD) {

                // 640×640 基準の座標を、レターボックス補正前に戻す
                float bx = cx * 640 - lb.padX;
                float by = cy * 640 - lb.padY;
                float bw = w  * 640;
                float bh = h  * 640;

                // スケールを元画像サイズに合わせて補正する
                bx /= lb.scale;
                by /= lb.scale;
                bw /= lb.scale;
                bh /= lb.scale;

                // 検出結果を整数座標として保存する
                detection.detected = true;
                detection.x = (int)(bx - bw / 2);
                detection.y = (int)(by - bh / 2);
                detection.width  = (int)bw;
                detection.height = (int)bh;
                detection.score = bestScore;

                break;
            }
        }
        return detection;
    }



    /**
     * レターボックス処理
     * 元画像をアスペクト比維持のまま 640×640 に変換
     * 
     * @param src
     * @return
     */
    private static LetterboxResult letterbox(BufferedImage src) {

        // 元画像の幅と高さを取得
        int w = src.getWidth();
        int h = src.getHeight();

        // 縦横の長い方を 640 に合わせたスケールを計算する
        float scale = 640f / Math.max(w, h);

        // リサイズ後の幅と高さを計算
        int nw = Math.round(w * scale);
        int nh = Math.round(h * scale);

        // 元画像をスケール変換してリサイズ
        BufferedImage resized =
                new BufferedImage(nw, nh, BufferedImage.TYPE_3BYTE_BGR);
        Graphics2D g = resized.createGraphics();
        g.drawImage(src, 0, 0, nw, nh, null);
        g.dispose();

        // 640×640 のキャンバスを作成
        BufferedImage canvas =
                new BufferedImage(640, 640, BufferedImage.TYPE_3BYTE_BGR);
        Graphics2D g2 = canvas.createGraphics();

        // 余白部分をグレーで塗りつぶし
        g2.setColor(new Color(114, 114, 114));
        g2.fillRect(0, 0, 640, 640);

        // リサイズ画像を中央に配置するための余白量を計算
        int padX = (640 - nw) / 2;
        int padY = (640 - nh) / 2;

        // キャンバスの中央に画像を貼り付け
        g2.drawImage(resized, padX, padY, null);
        g2.dispose();

        // レターボックス結果をまとめて返す
        LetterboxResult r = new LetterboxResult();
        r.image = canvas;
        r.scale = scale;
        r.padX = padX;
        r.padY = padY;
        return r;
    }

    /**
     * BufferedImageをYOLOv8用のCHW形式float配列に変換する
     * @param img
     * @return
     */
    private static float[] preprocess(BufferedImage img) {

        float[] data = new float[3 * 640 * 640];

        int area = 640 * 640;

        // 上から下へ、左から右へ画素を読む
        for (int y = 0; y < 640; y++) {
            for (int x = 0; x < 640; x++) {

                // (x,y) のピクセルの色を取得
                int rgb = img.getRGB(x, y);

                // 赤・緑・青をそれぞれ取り出す
                int red = (rgb >> 16) & 0xFF;
                int green = (rgb >> 8)  & 0xFF;
                int blue = rgb & 0xFF;

                int pos = y * 640 + x;

                data[pos]           = red / 255.0f;
                data[pos + area]    = green / 255.0f;
                data[pos + area*2]  = blue / 255.0f;
            }
        }

        return data;
    }

}
