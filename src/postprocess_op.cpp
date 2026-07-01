#include "paddle_ocr/postprocess_op.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "clipper.h"

namespace paddle_ocr_mnn {

namespace {
template <class T>
T clamp(T x, T lo, T hi) {
    return std::max(lo, std::min(x, hi));
}

bool xsort_int(const std::vector<int> &a, const std::vector<int> &b) {
    return a[0] < b[0];
}
bool xsort_fp32(const std::vector<float> &a, const std::vector<float> &b) {
    return a[0] < b[0];
}

std::vector<std::vector<float>> mat_to_vector(const cv::Mat &m) {
    std::vector<std::vector<float>> out;
    out.reserve(m.rows);
    for (int i = 0; i < m.rows; ++i) {
        std::vector<float> row;
        row.reserve(m.cols);
        for (int j = 0; j < m.cols; ++j) {
            row.push_back(m.at<float>(i, j));
        }
        out.push_back(std::move(row));
    }
    return out;
}
}  // namespace

void DBPostProcessor::GetContourArea(const std::vector<std::vector<float>> &box,
                                      float unclip_ratio, float &distance) {
    const int pts_num = 4;
    float area = 0.f;
    float dist = 0.f;
    for (int i = 0; i < pts_num; ++i) {
        area += box[i][0] * box[(i + 1) % pts_num][1] -
                box[i][1] * box[(i + 1) % pts_num][0];
        dist += std::sqrt(std::pow(box[i][0] - box[(i + 1) % pts_num][0], 2) +
                          std::pow(box[i][1] - box[(i + 1) % pts_num][1], 2));
    }
    area = std::fabs(area / 2.0f);
    distance = area * unclip_ratio / dist;
}

cv::RotatedRect DBPostProcessor::UnClip(const std::vector<std::vector<float>> &box,
                                         float unclip_ratio) {
    float distance = 1.f;
    GetContourArea(box, unclip_ratio, distance);

    ClipperLib::ClipperOffset offset;
    ClipperLib::Path p;
    p << ClipperLib::IntPoint(int(box[0][0]), int(box[0][1]))
      << ClipperLib::IntPoint(int(box[1][0]), int(box[1][1]))
      << ClipperLib::IntPoint(int(box[2][0]), int(box[2][1]))
      << ClipperLib::IntPoint(int(box[3][0]), int(box[3][1]));
    offset.AddPath(p, ClipperLib::jtRound, ClipperLib::etClosedPolygon);

    ClipperLib::Paths soln;
    offset.Execute(soln, distance);
    std::vector<cv::Point2f> points;
    for (size_t j = 0; j < soln.size(); ++j) {
        for (size_t i = 0; i < soln[soln.size() - 1].size(); ++i) {
            points.emplace_back(soln[j][i].X, soln[j][i].Y);
        }
    }
    if (points.empty()) {
        return cv::RotatedRect(cv::Point2f(0, 0), cv::Size2f(1, 1), 0);
    }
    return cv::minAreaRect(points);
}

std::vector<std::vector<float>>
DBPostProcessor::GetMiniBoxes(const cv::RotatedRect &box, float &ssid) {
    ssid = std::max(box.size.width, box.size.height);

    cv::Mat points;
    cv::boxPoints(box, points);

    auto array = mat_to_vector(points);
    std::sort(array.begin(), array.end(), xsort_fp32);

    std::vector<float> idx1 = array[0], idx2 = array[1], idx3 = array[2],
                       idx4 = array[3];
    if (array[3][1] <= array[2][1]) {
        idx2 = array[3];
        idx3 = array[2];
    } else {
        idx2 = array[2];
        idx3 = array[3];
    }
    if (array[1][1] <= array[0][1]) {
        idx1 = array[1];
        idx4 = array[0];
    } else {
        idx1 = array[0];
        idx4 = array[1];
    }

    array[0] = idx1;
    array[1] = idx2;
    array[2] = idx3;
    array[3] = idx4;
    return array;
}

float DBPostProcessor::PolygonScoreAcc(const std::vector<cv::Point> &contour,
                                        const cv::Mat &pred) {
    int width = pred.cols;
    int height = pred.rows;
    std::vector<float> box_x, box_y;
    for (const auto &p : contour) {
        box_x.push_back(static_cast<float>(p.x));
        box_y.push_back(static_cast<float>(p.y));
    }
    int xmin = clamp(static_cast<int>(std::floor(*std::min_element(box_x.begin(), box_x.end()))), 0, width - 1);
    int xmax = clamp(static_cast<int>(std::ceil(*std::max_element(box_x.begin(), box_x.end()))),  0, width - 1);
    int ymin = clamp(static_cast<int>(std::floor(*std::min_element(box_y.begin(), box_y.end()))), 0, height - 1);
    int ymax = clamp(static_cast<int>(std::ceil(*std::max_element(box_y.begin(), box_y.end()))),  0, height - 1);

    cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
    std::vector<cv::Point> shifted(contour.size());
    for (size_t i = 0; i < contour.size(); ++i) {
        shifted[i] = cv::Point(contour[i].x - xmin, contour[i].y - ymin);
    }
    const cv::Point *ppt[1] = {shifted.data()};
    int npt[] = {static_cast<int>(shifted.size())};
    cv::fillPoly(mask, ppt, npt, 1, cv::Scalar(1));

    cv::Mat cropped;
    pred(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)).copyTo(cropped);
    return cv::mean(cropped, mask)[0];
}

float DBPostProcessor::BoxScoreFast(const std::vector<std::vector<float>> &box_array,
                                      const cv::Mat &pred) {
    int width  = pred.cols;
    int height = pred.rows;
    float bx[4] = {box_array[0][0], box_array[1][0], box_array[2][0], box_array[3][0]};
    float by[4] = {box_array[0][1], box_array[1][1], box_array[2][1], box_array[3][1]};
    int xmin = clamp(static_cast<int>(std::floor(*std::min_element(bx, bx + 4))), 0, width - 1);
    int xmax = clamp(static_cast<int>(std::ceil(*std::max_element(bx, bx + 4))),  0, width - 1);
    int ymin = clamp(static_cast<int>(std::floor(*std::min_element(by, by + 4))), 0, height - 1);
    int ymax = clamp(static_cast<int>(std::ceil(*std::max_element(by, by + 4))),  0, height - 1);

    cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
    cv::Point pts[4] = {
        cv::Point(static_cast<int>(box_array[0][0]) - xmin, static_cast<int>(box_array[0][1]) - ymin),
        cv::Point(static_cast<int>(box_array[1][0]) - xmin, static_cast<int>(box_array[1][1]) - ymin),
        cv::Point(static_cast<int>(box_array[2][0]) - xmin, static_cast<int>(box_array[2][1]) - ymin),
        cv::Point(static_cast<int>(box_array[3][0]) - xmin, static_cast<int>(box_array[3][1]) - ymin),
    };
    const cv::Point *ppt[1] = {pts};
    int npt[] = {4};
    cv::fillPoly(mask, ppt, npt, 1, cv::Scalar(1));

    cv::Mat cropped;
    pred(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)).copyTo(cropped);
    return cv::mean(cropped, mask)[0];
}

std::vector<std::vector<int>>
DBPostProcessor::OrderPointsClockwise(std::vector<std::vector<int>> pts) {
    auto box = pts;
    std::sort(box.begin(), box.end(), xsort_int);
    std::vector<std::vector<int>> leftmost  = {box[0], box[1]};
    std::vector<std::vector<int>> rightmost = {box[2], box[3]};
    if (leftmost[0][1] > leftmost[1][1]) std::swap(leftmost[0], leftmost[1]);
    if (rightmost[0][1] > rightmost[1][1]) std::swap(rightmost[0], rightmost[1]);
    return {leftmost[0], rightmost[0], rightmost[1], leftmost[1]};
}

std::vector<std::vector<std::vector<int>>>
DBPostProcessor::BoxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap,
                                  float box_thresh, float unclip_ratio,
                                  const std::string &score_mode) {
    const int min_size = 3;
    const int max_candidates = 1000;
    int width  = bitmap.cols;
    int height = bitmap.rows;

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(bitmap, contours, hierarchy, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    const int num_contours = std::min(static_cast<int>(contours.size()), max_candidates);
    std::vector<std::vector<std::vector<int>>> boxes;

    for (int i = 0; i < num_contours; ++i) {
        if (contours[i].size() <= 2) continue;
        float ssid = 0.f;
        cv::RotatedRect box = cv::minAreaRect(contours[i]);
        auto array = GetMiniBoxes(box, ssid);
        auto box_for_unclip = array;

        if (ssid < min_size) continue;

        float score = score_mode == "slow"
                          ? PolygonScoreAcc(contours[i], pred)
                          : BoxScoreFast(array, pred);
        if (score < box_thresh) continue;

        cv::RotatedRect points = UnClip(box_for_unclip, unclip_ratio);
        if (points.size.height < 1.001f && points.size.width < 1.001f) continue;

        auto cliparray = GetMiniBoxes(points, ssid);
        if (ssid < min_size + 2) continue;

        int dest_width  = pred.cols;
        int dest_height = pred.rows;
        std::vector<std::vector<int>> intcliparray;
        for (int k = 0; k < 4; ++k) {
            std::vector<int> a{
                static_cast<int>(clamp(std::round(cliparray[k][0] / static_cast<float>(width)  * dest_width),  0.f, static_cast<float>(dest_width))),
                static_cast<int>(clamp(std::round(cliparray[k][1] / static_cast<float>(height) * dest_height), 0.f, static_cast<float>(dest_height))),
            };
            intcliparray.push_back(a);
        }
        boxes.push_back(intcliparray);
    }
    return boxes;
}

std::vector<std::vector<std::vector<int>>>
DBPostProcessor::FilterTagDetRes(std::vector<std::vector<std::vector<int>>> boxes,
                                  float ratio_h, float ratio_w,
                                  const cv::Mat &srcimg) {
    const int oriimg_h = srcimg.rows;
    const int oriimg_w = srcimg.cols;
    std::vector<std::vector<std::vector<int>>> result;
    for (auto &b : boxes) {
        b = OrderPointsClockwise(b);
        for (auto &pt : b) {
            pt[0] = clamp(static_cast<int>(pt[0] / ratio_w), 0, oriimg_w - 1);
            pt[1] = clamp(static_cast<int>(pt[1] / ratio_h), 0, oriimg_h - 1);
        }
    }
    for (auto &b : boxes) {
        const int w = static_cast<int>(std::sqrt(std::pow(b[0][0] - b[1][0], 2) +
                                                  std::pow(b[0][1] - b[1][1], 2)));
        const int h = static_cast<int>(std::sqrt(std::pow(b[0][0] - b[3][0], 2) +
                                                  std::pow(b[0][1] - b[3][1], 2)));
        if (w <= 4 || h <= 4) continue;
        result.push_back(b);
    }
    return result;
}

}  // namespace paddle_ocr_mnn